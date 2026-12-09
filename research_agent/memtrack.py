from __future__ import annotations

import os
import re
import struct
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

from . import config, logutil


# --- Legacy name-based estimates (fallback when no local model file) ---

def _parse_model_size(model_name: str) -> Optional[float]:
    match = re.search(r"(\d+(?:\.\d+)?)\s*[Bb]", model_name)
    if match:
        return float(match.group(1))
    return None


def _parse_quantization(model_name: str) -> float:
    if "4bit" in model_name.lower() or "4-bit" in model_name.lower():
        return 0.5
    if "8bit" in model_name.lower() or "8-bit" in model_name.lower():
        return 1.0
    if "16bit" in model_name.lower() or "16-bit" in model_name.lower():
        return 2.0
    return 2.0


def _estimate_weight_gb(model_name: str) -> float:
    params_b = _parse_model_size(model_name)
    if params_b is None:
        return 0.0
    bytes_per_param = _parse_quantization(model_name)
    return params_b * bytes_per_param


def _estimate_kv_cache_mb(prompt_tokens: int) -> float:
    if prompt_tokens <= 0:
        return 0.0
    per_token_mb = 1.25
    return prompt_tokens * per_token_mb / 1000.0


# --- Real sizes from the local model file, when available ---
# Weights = actual GGUF file size. KV per token = full-attention layers
# (counted from attn_k tensors) x KV heads x (key dims x bytes/elem for
# KV_CACHE_TYPE_K + value dims x bytes/elem for KV_CACHE_TYPE_V). The
# GGUF header parse is cached per path; any failure falls back to the
# estimates above.

def _fmt_bytes(n: int) -> str:
    if n >= 2**30:
        return f"{n / 2**30:.1f} GiB"
    if n >= 2**20:
        return f"{n / 2**20:.0f} MiB"
    return f"{n / 2**10:.0f} KiB"


def _cache_roots() -> list[Path]:
    roots: list[Path] = []
    env = os.getenv("LLAMA_CACHE")
    if env:
        roots.append(Path(env).expanduser())
    roots.append(Path.home() / ".local" / "models")
    xdg = os.getenv("XDG_CACHE_HOME")
    roots.append(
        Path(xdg).expanduser() / "llama.cpp" if xdg else Path.home() / ".cache" / "llama.cpp"
    )
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    out: list[Path] = []
    for r in roots:
        if r not in out:
            out.append(r)
    return out


def _resolve_model_file(model_name: str) -> Optional[str]:
    """Local GGUF path for a .gguf path or HF repo id[:quant], else None."""
    if os.path.isfile(model_name):
        return model_name
    repo, _, quant = model_name.partition(":")
    if "/" not in repo:
        return None
    repo_dir = "models--" + repo.replace("/", "--")
    for root in _cache_roots():
        snaps = root / repo_dir / "snapshots"
        if not snaps.is_dir():
            continue
        if config.LLM_HF_FILE:
            hits = sorted(snaps.glob(f"*/{config.LLM_HF_FILE}"))
            if hits:
                return str(hits[0])
        ggufs = sorted(snaps.glob("*/*.gguf"))
        if not ggufs:
            continue
        if quant:
            q = quant.lower()
            non_mtp = [
                p for p in ggufs
                if q in p.name.lower() and not p.name.lower().endswith("-mtp.gguf")
            ]
            if non_mtp:
                return str(non_mtp[0])
            hits = [p for p in ggufs if q in p.name.lower()]
            if hits:
                return str(hits[0])
        return str(max(ggufs, key=lambda p: p.stat().st_size))
    return None


def _hf_cache_weight_bytes(model_name: str) -> int:
    """Total size of a repo's files in a local HF/llama cache (0 = unknown)."""
    repo = model_name.split(":")[0]
    if "/" not in repo:
        return 0
    repo_dir = "models--" + repo.replace("/", "--")
    total = 0
    seen: set[str] = set()
    for root in _cache_roots():
        snaps = root / repo_dir / "snapshots"
        if not snaps.is_dir():
            continue
        for p in snaps.rglob("*"):
            if p.is_file():
                real = os.path.realpath(p)
                if real in seen:
                    continue
                seen.add(real)
                try:
                    total += os.path.getsize(real)
                except OSError:
                    pass
        if total:
            break
    return total


_SCALAR_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_SCALAR_SIZE = {t: struct.calcsize(f) for t, f in _SCALAR_FMT.items()}


_KV_BYTES_PER_ELEM = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "f8_e4m3": 1.0,
    "q8_0": 34 / 32,  # 32 int8 + fp16 scale, per 32-element block
    "q4_0": 18 / 32,  # 16 packed nibbles + fp16 scale
    "q4_1": 20 / 32,  # 16 packed nibbles + fp16 scale and min
}


def _kv_bytes_per_elem(type_name: str) -> float:
    return _KV_BYTES_PER_ELEM.get(type_name.lower(), 2.0)


def _parse_gguf_kv_per_token(path: str, type_k: str, type_v: str) -> int:
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return 0
        version = struct.unpack("<I", f.read(4))[0]
        lfmt = "<I" if version == 2 else "<Q"  # length/count field width

        def u(fmt: str) -> int:
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def string() -> str:
            return f.read(u(lfmt)).decode("utf-8", "replace")

        def skip_value(t: int) -> None:
            if t == 8:  # string
                f.seek(u(lfmt), 1)
            elif t == 9:  # array
                et = u("<I")
                n = u(lfmt)
                if et == 8:
                    for _ in range(n):
                        f.seek(u(lfmt), 1)
                else:
                    f.seek(_SCALAR_SIZE.get(et, 0) * n, 1)
            else:
                f.seek(_SCALAR_SIZE.get(t, 0), 1)

        def value(t: int):
            if t == 8:
                return string()
            fmt = _SCALAR_FMT.get(t)
            return u(fmt) if fmt else None

        n_tensors = u(lfmt)
        n_kv = u(lfmt)
        needed = (
            ".block_count",
            ".full_attention_interval",
            ".attention.head_count_kv",
            ".attention.key_length",
            ".attention.value_length",
        )
        kv: dict[str, object] = {}
        for _ in range(n_kv):
            key = string()
            t = u("<I")
            if key.endswith(needed):
                kv[key] = value(t)
            else:
                skip_value(t)

        attn_layers: set[int] = set()
        for _ in range(n_tensors):
            name = string()
            for _ in range(u("<I")):
                u("<Q")
            u("<I")  # tensor type
            u("<Q")  # offset
            m = re.match(r"blk\.(\d+)\.attn_k\.weight$", name)
            if m:
                attn_layers.add(int(m.group(1)))

        def find(suffix: str):
            for k, v in kv.items():
                if k.endswith(suffix):
                    return v
            return None

        layers = len(attn_layers)
        if not layers:
            block_count = find(".block_count") or 0
            interval = find(".full_attention_interval") or 0
            layers = (block_count // interval) if interval else block_count
        kv_heads = find(".attention.head_count_kv") or 0
        k_len = find(".attention.key_length") or 0
        v_len = find(".attention.value_length") or k_len
        if layers and kv_heads and k_len and v_len:
            per_token = layers * kv_heads * (
                k_len * _kv_bytes_per_elem(type_k)
                + v_len * _kv_bytes_per_elem(type_v)
            )
            return int(round(per_token))
        return 0


@lru_cache(maxsize=8)
def _gguf_kv_per_token(path: str, type_k: str, type_v: str) -> int:
    try:
        return _parse_gguf_kv_per_token(path, type_k, type_v)
    except Exception:
        return 0


def _model_memory(model_name: str) -> Tuple[int, int]:
    """(weights_bytes, kv_bytes_per_token); 0 means unknown -> estimate."""
    path = _resolve_model_file(model_name)
    if path:
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        return size, _gguf_kv_per_token(
            path, config.KV_CACHE_TYPE_K, config.KV_CACHE_TYPE_V
        )
    return _hf_cache_weight_bytes(model_name), 0


def step_footer(
    step: int,
    llm_time: float,
    tool_time: float,
    fetch_time: float,
    total_time: float,
    tool_count: int,
    fetch_count: int,
    prompt_tokens: int,
    context_total: int,
    model_name: Optional[str] = None,
    last_prompt_tokens: Optional[int] = None,
) -> str:
    """Boxed step summary: timing row + memory/context row."""
    if model_name is None:
        model_name = config.LLM_MODEL

    weights_bytes, per_token = _model_memory(model_name)
    if weights_bytes:
        weights_s = _fmt_bytes(weights_bytes)
    else:
        weights_s = f"{_estimate_weight_gb(model_name):.1f} GB (est)"
    if per_token:
        alloc = per_token * context_total
        used_tokens = prompt_tokens if last_prompt_tokens is None else last_prompt_tokens
        used = per_token * max(0, min(used_tokens, context_total))
        kv_s = f"{_fmt_bytes(alloc)} alloc · {_fmt_bytes(used)} used"
    else:
        kv_s = f"{_estimate_kv_cache_mb(prompt_tokens):.1f} MB (est)"

    row = (
        logutil.cyan("LLM") + logutil.dim(":") + f" {llm_time:>6.1f}s"
        + "   " + logutil.yellow("tools") + logutil.dim(":") + f" {tool_time:>6.1f}s"
        + "   " + logutil.green("fetch") + logutil.dim(":") + f" {fetch_time:>6.1f}s"
        + "   " + logutil.bold("total") + logutil.dim(":") + f" {total_time:>6.1f}s"
        + logutil.dim(f"   · {tool_count} calls + {fetch_count} fetches")
    )
    mem = (
        logutil.dim("weights") + logutil.dim(":") + f" {weights_s}"
        + "   " + logutil.dim("kv cache") + logutil.dim(":") + f" {kv_s}"
        + "   " + logutil.dim("context") + logutil.dim(":") + " "
        + logutil.context_bar(prompt_tokens, context_total, width=12)
    )
    return logutil.box([row, mem], f" step {step} ")
