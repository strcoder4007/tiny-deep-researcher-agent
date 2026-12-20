"""Runtime self-knowledge for the system prompt.

The model should answer questions about itself (which model, how much
VRAM, what context window, what it can/can't do) from facts instead of
guessing, and should shape its behavior (chunking, brief reasoning,
hardware-feasible advice) around this machine's real budgets.

Facts come from config + the local GGUF (via memtrack) + one cached
hardware probe + a best-effort server query for the native context.
Anything unprobeable is omitted rather than invented. Static facts
only: keeping the block identical across turns preserves the server's
prefix cache.
"""
from __future__ import annotations

import json
import platform
import re
import subprocess
import urllib.request
from functools import lru_cache
from typing import Optional

from . import config, memtrack


def _parse_nvidia_smi(line: str) -> Optional[dict]:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        return None
    try:
        mib = int(float(parts[-1]))
    except ValueError:
        return None
    return {"name": parts[0], "vram_mib": mib}


@lru_cache(maxsize=1)
def _gpu_info() -> Optional[dict]:
    """GPU name + total VRAM (MiB) via nvidia-smi, cached for the process."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            return _parse_nvidia_smi(out.stdout.strip().splitlines()[0])
    except Exception:
        pass
    if platform.system() == "Darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3
            )
            gib = int(out.stdout.strip()) / 2**30
            return {"name": "Apple Silicon (unified memory)", "vram_mib": int(gib * 1024)}
        except Exception:
            return None
    return None


@lru_cache(maxsize=1)
def _server_native_ctx() -> Optional[int]:
    """Native (trained) context from the server's /models meta, or None."""
    try:
        url = config.LLM_BASE_URL.rstrip("/") + "/models"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read())
        meta = (data.get("data") or [{}])[0].get("meta") or {}
        n = meta.get("n_ctx_train")
        return int(n) if n else None
    except Exception:
        return None


def _quant_label(model_name: str) -> Optional[str]:
    m = re.search(r"(Q\d_[A-Z0-9]+|Q\d+_K_M|IQ\d+_[A-Z0-9]*|BF16|F16)", model_name)
    if m:
        return m.group(1)
    low = model_name.lower()
    if "4bit" in low or "4-bit" in low:
        return "4-bit"
    if "8bit" in low or "8-bit" in low:
        return "8-bit"
    return None


def _sandbox_enabled() -> bool:
    try:
        from .tools import TOOL_REGISTRY

        return "run_python" in TOOL_REGISTRY or "run_shell" in TOOL_REGISTRY
    except Exception:
        return config.SANDBOX_ENABLED


def _search_desc() -> str:
    if config.SEARCH_PROVIDER == "you":
        return "You.com search API"
    if config.SEARCH_PROVIDER == "ddg":
        return "DuckDuckGo" + (" with Bing fallback" if config.SEARCH_FALLBACK else "")
    if config.YDC_API_KEY:
        return "You.com search API (DuckDuckGo/Bing fallback)"
    return "DuckDuckGo" + (" with Bing fallback" if config.SEARCH_FALLBACK else "")


def _format_self_knowledge(f: dict) -> str:
    lines = ["## About you and this machine"]
    bits = []
    if f.get("params_b"):
        bits.append(f"{f['params_b']:g}B parameters")
    if f.get("quant"):
        bits.append(f"{f['quant']} quantization")
    model_line = f"- Model: `{f['model']}`"
    if bits:
        model_line += " (" + ", ".join(bits) + ")"
    lines.append(model_line)
    native = f" ({f['native_ctx']:,} native)" if f.get("native_ctx") else ""
    lines.append(
        f"- Context window: {f['num_ctx']:,} tokens served{native}; prompt and "
        f"reply share it, and the per-reply cap is {f['max_tokens']:,} tokens "
        f"including reasoning."
    )
    if f.get("weights_bytes"):
        mem = f"- Memory: weights occupy {memtrack._fmt_bytes(f['weights_bytes'])}"
        if f.get("kv_alloc_bytes"):
            mem += (
                f" and the KV cache allocation is "
                f"{memtrack._fmt_bytes(f['kv_alloc_bytes'])} at this context"
            )
        lines.append(mem + ".")
    if f.get("gpu"):
        g = f["gpu"]
        lines.append(
            f"- Hardware: {g['name']} with {g['vram_mib']:,} MiB VRAM. "
            f"Generation is single-slot and slow (tens of tokens/sec): keep "
            f"reasoning brief on large generation tasks so reasoning plus "
            f"content fit the per-reply budget."
        )
    lines.append(
        f"- Serving: {f['backend']} backend, reasoning always on "
        f"(effort {f.get('reasoning_effort', 'medium')}; your thinking trace "
        f"is separate from your answer/tool calls and is not carried into "
        f"later context)."
    )
    lines.append(
        f"- Files: you can read/write only inside the workspace directory "
        f"`{f['workspace']}` (relative paths like `snake.html` — don't "
        f"prefix them with the directory name); secrets like .env are denied. "
        f"Reports and files requested by the user must be saved there with "
        f"write_file. Code execution: "
        + (
            "run_python and run_shell are available (offline sandbox; code can "
            "read $WORKSPACE_DIR read-only and save outputs via $OUTPUT_DIR)."
            if f.get("sandbox")
            else "run_python is NOT available — do not claim you ran code."
        )
    )
    lines.append(f"- Web search: {f['search_desc']}.")
    lines.append(
        "- Memory: short-term conversation context lasts this REPL session; "
        "long-term notes persist across runs in Chroma (advanced_memory/) "
        "via remember/recall_memory. Tool results are digested after "
        "2 steps and history compressed at 80% of the window — don't "
        "re-read whole files repeatedly; use offset/limit."
    )
    lines.append(
        "- When advising what this machine can run, ground estimates in "
        "the figures above (e.g. a second LLM alongside you, or "
        "unquantized KV at a larger context, would exceed VRAM). Say "
        "plainly what you cannot do instead of implying otherwise."
    )
    return "\n".join(lines)


def build_self_knowledge() -> str:
    weights_bytes, per_token = memtrack._model_memory(config.LLM_MODEL)
    facts = {
        "model": config.LLM_MODEL,
        "params_b": memtrack._parse_model_size(config.LLM_MODEL),
        "quant": _quant_label(config.LLM_MODEL),
        "num_ctx": config.LLM_NUM_CTX,
        "native_ctx": _server_native_ctx(),
        "max_tokens": config.LLM_MAX_TOKENS,
        "reasoning_effort": config.REASONING_EFFORT,
        "weights_bytes": weights_bytes,
        "kv_alloc_bytes": per_token * config.LLM_NUM_CTX if per_token else 0,
        "gpu": _gpu_info(),
        "backend": config.LLM_BACKEND,
        "workspace": config.FILE_WORKSPACE_DIR,
        "sandbox": _sandbox_enabled(),
        "search_desc": _search_desc(),
    }
    return _format_self_knowledge(facts)
