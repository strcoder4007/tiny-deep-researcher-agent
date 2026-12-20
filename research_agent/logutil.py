from __future__ import annotations

import os
import re
from typing import Any, List, Optional, TextIO

_USE_COLOR = os.getenv("NO_COLOR") is None and os.getenv("TERM", "") != "dumb"
_log_file: Optional[TextIO] = None
_quiet = False


def set_quiet(value: bool) -> None:
    """Suppress terminal output while still writing the plain-text run log."""
    global _quiet
    _quiet = value


def is_quiet() -> bool:
    return _quiet


def set_log_file(path: str) -> None:
    global _log_file
    _log_file = open(path, "a", encoding="utf-8")


def close_log() -> None:
    global _log_file
    if _log_file is not None:
        _log_file.close()
        _log_file = None


def _print(msg: str) -> None:
    if not _quiet:
        print(msg)
    if _log_file is not None:
        _log_file.write(strip_ansi(msg) + "\n")
        _log_file.flush()


def log_only(msg: str) -> None:
    """Write to the log file without printing to the terminal."""
    if _log_file is not None:
        _log_file.write(strip_ansi(msg) + "\n")
        _log_file.flush()


def _c(code: str, text: str) -> str:
    if not _USE_COLOR:
        return text
    return f"{code}{text}{C.RESET}"


class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"


def strip_ansi(text: str) -> str:
    return re.sub(r"\033\[[0-9;]*m", "", text)


def bold(text: str) -> str:
    return _c(C.BOLD, text)


def dim(text: str) -> str:
    return _c(C.DIM, text)


def red(text: str) -> str:
    return _c(C.RED, text)


def green(text: str) -> str:
    return _c(C.GREEN, text)


def yellow(text: str) -> str:
    return _c(C.YELLOW, text)


def blue(text: str) -> str:
    return _c(C.BLUE, text)


def magenta(text: str) -> str:
    return _c(C.MAGENTA, text)


def cyan(text: str) -> str:
    return _c(C.CYAN, text)


def user(text: str) -> str:
    return green(bold(f" you: {text}"))


def agent(text: str) -> str:
    return cyan(bold(f" agent: {text}"))


def success(text: str) -> str:
    return green(f" ✓ {text}")


def error(text: str) -> str:
    return red(bold(f" ✗ {text}"))


def header(text: str) -> str:
    return magenta(bold(text))


def separator() -> str:
    return dim("─" * 50)


def box(lines: List[str], title: str = "", color: str = C.CYAN) -> str:
    """Wrap lines in a rounded box; ``title`` sits in the top border."""
    width = max(len(strip_ansi(line)) for line in lines)
    inner = ["│ " + line + " " * (width - len(strip_ansi(line))) + " │" for line in lines]
    t = _c(color, title) if title else ""
    tlen = len(strip_ansi(t))
    top = "╭─" + t + "─" * max(1, width + 1 - tlen) + "╮"
    bot = "╰" + "─" * (width + 2) + "╯"
    return "\n".join([top] + inner + [bot])


def tool_result(result: Any) -> str:
    if isinstance(result, dict) and "error" in result:
        return red(f"  error: {result['error']}")
    if isinstance(result, dict):
        keys = ", ".join(result.keys())
        return green(f"  ok ({keys})")
    return green(f"  ok: {truncate(str(result), 120)}")


def abbr(n: int) -> str:
    """Compact number abbreviation: 1500 -> 1.5K, 78000 -> 78K."""
    if n < 1000:
        return str(n)
    if n < 1_000_000:
        return f"{n / 1000:.1f}K".rstrip("0").rstrip(".")
    return f"{n / 1_000_000:.1f}M".rstrip("0").rstrip(".")


def context_bar(used: int, total: int, width: int = 20) -> str:
    """Render a colored context-usage bar (used/total)."""
    if total <= 0:
        pct = 0.0
    else:
        pct = min(used / total, 1.0)
    filled = int(round(pct * width))
    bar = "█" * filled + "░" * (width - filled)
    pct_str = f"{pct * 100:.1f}%"
    color = C.GREEN
    if pct > 0.85:
        color = C.RED
    elif pct > 0.6:
        color = C.YELLOW
    return _c(color, bar) + dim(f" {abbr(used)}/{abbr(total)} ({pct_str})")


def node_label(name: str) -> str:
    return _c(C.CYAN + C.BOLD, f"[{name}]")


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def truncate(text: str, limit: int = 200) -> str:
    text = _collapse_ws(text)
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def tool_step(step: int, tool_name: str, preview: str, limit: int = 200) -> str:
    """Colored per-tool line for the agent loop, aligned under the step box."""
    parts = [dim("│ "), node_label(f"step {step}"), dim(" · "), yellow(tool_name)]
    if preview:
        parts.append(dim(" · ") + truncate(preview, limit))
    return "".join(parts)


def stage(label: str) -> str:
    """Return a colored stage indicator."""
    return cyan(f"[{label}]")


def tokens_per_second(
    output_tokens: int,
    generation_time: float = 0.0,
    elapsed: float = 0.0,
    ttft: float = 0.0,
) -> float:
    """Decode throughput: completion tokens over generation time.

    Generation time excludes prompt ingestion / TTFT. If it was not measured
    directly, derive it from ``elapsed - ttft``. Returns 0 when there is no
    usable generation time or token count.
    """
    gen = generation_time if generation_time > 0 else max(elapsed - ttft, 0.0)
    if output_tokens <= 0 or gen <= 0:
        return 0.0
    return output_tokens / gen


def status_line(
    elapsed: float,
    tokens: int,
    prompt_tokens: int,
    context_total: int,
    ttft: float = 0.0,
    gen_time: float = 0.0,
) -> str:
    """One-line LLM status: tok/s, tokens in/out, latency, context usage."""
    out_tokens = max(tokens - prompt_tokens, 0)
    # Decode speed only: completion tokens over generation time (excluding
    # prompt ingestion/ttft). Counting prompt tokens inflated tok/s.
    tps = tokens_per_second(out_tokens, gen_time, elapsed, ttft)
    parts = [
        yellow(bold(f"{tps:.1f} tok/s")),
        dim(" · "),
        dim("in ") + magenta(f"{abbr(prompt_tokens)}"),
        dim(" · "),
        dim("out ") + cyan(f"{abbr(out_tokens)}"),
        dim(" · "),
        dim("time ") + blue(f"{elapsed:.1f}s"),
    ]
    if ttft > 0:
        parts += [dim(" · "), dim("ttft ") + blue(f"{ttft:.2f}s")]
    if context_total > 0:
        parts += [dim(" · "), dim("ctx ") + context_bar(prompt_tokens, context_total, width=14)]
    return "".join(parts)


def run_summary(
    total_steps: int,
    total_time: float,
    total_tool_time: float,
    total_fetch_time: float,
    total_tokens: int,
    prompt_tokens: int,
    context_used: int,
    context_total: int,
    errors: List[str],
    gen_time: float = 0.0,
) -> str:
    """Return a colored end-of-run summary block."""
    out_tokens = max(total_tokens - prompt_tokens, 0)
    lines = [
        dim("  Steps:   ") + bold(str(total_steps)),
        dim("  LLM:     ") + blue(f"{total_time:.1f}s"),
    ]
    if total_tool_time > 0:
        lines.append(dim("  Tools:   ") + yellow(f"{total_tool_time:.1f}s"))
    if total_fetch_time > 0:
        lines.append(dim("  Fetch:   ") + green(f"{total_fetch_time:.1f}s"))
    if total_tokens > 0:
        # Completion tokens over generation time (fallback: LLM wall time).
        avg = tokens_per_second(out_tokens, gen_time, total_time)
        lines.append(dim("  Speed:   ") + yellow(bold(f"{avg:.1f} tok/s")))
        lines.append(
            dim("  Tokens:  ")
            + magenta(f"{abbr(prompt_tokens)} in")
            + dim(" · ")
            + cyan(f"{abbr(out_tokens)} out")
            + dim(" · ")
            + bold(f"{abbr(total_tokens)} total")
        )
    if context_total > 0:
        lines.append(
            dim("  Context: ")
            + context_bar(context_used, context_total)
        )
    if errors:
        lines.append(dim("  Errors:  ") + red(bold(str(len(errors)))))
        for err in errors:
            lines.append(f"    {error(err)}")
    else:
        lines.append(dim("  Errors:  ") + success("none"))
    return box(lines, " Run Summary ", C.MAGENTA)