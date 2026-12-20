"""General-purpose local agent with a custom lightweight tool-calling loop.

No LangGraph: a simple step loop where the model either emits one or more JSON
tool calls (```json [{"tool": name, "args": {...}}, ...] ```) or a plain-text
final answer.  Multiple tool calls in a single turn are executed in parallel.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langsmith import traceable

from . import (
    citations,
    config,
    llm,
    logutil,
    memtrack,
    memory,
    retrieve,
    security,
    sources,
    traffic,
)
from .memory import ConversationMemory
from .tools import (
    TOOL_REGISTRY,
    ResearchTools,
    build_catalog,
    build_tools,
    domain_matches,
    get_tool,
    init_tools,
    _extract_json_object,
)
from .tools import finalize as _finalize


def _preview(result: Any) -> str:
    try:
        return json.dumps(result, ensure_ascii=False, default=str)
    except Exception:
        return str(result)


# Search/fetch tool blocks are noise in the terminal: log them to the run
# log only.  Errors still surface on the terminal (red line).
QUIET_TOOLS = {"web_search", "web_search_batch", "fetch_page", "fetch_page(auto)", "fetch_page(wave2)", "fetch_pages"}

# Tools that gather research material without making progress toward the
# final answer.  Used to detect model loops that never finish.
RESEARCH_TOOLS = {"web_search", "web_search_batch", "fetch_page", "fetch_pages", "recall_memory"}


def _strip_tool_call(text: str) -> str:
    """Drop a trailing JSON tool-call block (fenced or bare), keeping any
    surrounding prose so it can still serve as the final answer."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    parsed = _extract_json_object(cleaned)
    if parsed is None:
        return cleaned
    start = len(cleaned)
    for marker in ("```", "{", "["):
        idx = cleaned.find(marker)
        if idx != -1:
            start = min(start, idx)
    return cleaned[:start].strip()


def _looks_like_failed_tool_call(text: str) -> bool:
    """True when `text` looks like a tool call that failed to parse.

    The common case is a write_file payload truncated by the output
    budget mid-string: `_parse_tool_calls` returns nothing, and treating
    the raw JSON as the final answer would silently drop the action.
    """
    s = text.strip()
    if s.startswith("```"):
        s = s[3:].lstrip()
        if s.lower().startswith("json"):
            s = s[4:].lstrip()
    if s.startswith("<tool_call"):
        return True
    head = s[:400]
    if '"tool"' in head and "```" in head:
        # Prose-prefixed fenced tool call that failed to parse.
        return True
    return (s.startswith("{") or s.startswith("[")) and '"tool"' in s[:200]


def _log_tool(step: int, name: str, result: Any, elapsed: float = 0.0) -> None:
    """Print a tool step line + result, or log it only for quiet tools."""
    if name in QUIET_TOOLS and not (isinstance(result, dict) and "error" in result):
        logutil.log_only(
            logutil.tool_step(step, name, _preview(result))
            + logutil.dim(f"  {elapsed:.1f}s")
            + "\n"
            + logutil.tool_result(result)
        )
        return
    preview = _preview(result)
    logutil._print(
        logutil.tool_step(step, name, preview)
        + logutil.dim(f"  {elapsed:.1f}s")
    )
    logutil._print(logutil.tool_result(result))


# Kept as a module-level alias for older callers; implementation lives in
# tools/base.py so search ranking and auto-fetch share one matcher.
_domain_matches = domain_matches


def _for_message(result: Any) -> str:
    """Render a tool result for the message history, truncating page text.

    Fetched pages can be MAX_PAGE_CHARS long; appending several verbatim
    makes the next prompt huge (prompt tokens are the dominant cost and
    can push the LLM call past the client timeout).  The full result is
    still kept in ``steps`` and passed to the tools themselves.
    """
    if isinstance(result, dict) and isinstance(result.get("text"), str):
        text = result["text"]
        if len(text) > config.MESSAGE_PAGE_CHARS:
            result = {
                **result,
                "text": text[: config.MESSAGE_PAGE_CHARS] + "…[truncated]",
            }
    return _preview(result)


def _digest_message(msg: Any) -> str:
    """Return a one-line digest of a tool-result HumanMessage."""
    content = getattr(msg, "content", "")
    if not isinstance(content, str):
        return str(content)[: config.MESSAGE_DIGEST_MAX_CHARS]
    # Extract tool name from "Tool result (<name>):\n..."
    if content.startswith("Tool result ("):
        end = content.find("):")
        if end != -1:
            tool_name = content[len("Tool result ("):end]
            # Get first line of the actual result
            body = content[end + 2 :].strip()
            body = body.replace(security.UNTRUSTED_OPEN, "").replace(
                security.UNTRUSTED_CLOSE, ""
            )
            lines = [
                line.strip()
                for line in body.splitlines()
                if line.strip() and not line.strip().startswith("source: ")
            ]
            first_line = (lines[0] if lines else "")[: config.MESSAGE_DIGEST_MAX_CHARS]
            return f"Tool result ({tool_name}): {first_line}"
    return content[: config.MESSAGE_DIGEST_MAX_CHARS]


def _digest_old_messages(messages: List[Any], current_step: int) -> None:
    """Replace tool results older than the last ``MESSAGE_DIGEST_AFTER``
    steps with one-line digests.

    Every tool-result message carries its step number in
    ``additional_kwargs["step"]``, so the cutoff is by step, not by message
    count: one batched turn can produce a dozen tool results, and all of them
    stay verbatim until that whole step is old enough to digest.
    """
    keep = config.MESSAGE_DIGEST_AFTER
    if keep <= 0:
        return
    cutoff = current_step - keep
    for msg in messages:
        content = getattr(msg, "content", "")
        if not (isinstance(content, str) and content.startswith("Tool result (")):
            continue
        if (getattr(msg, "additional_kwargs", None) or {}).get("step", 0) > cutoff:
            continue
        # File reads are working data for multi-step coding (the model
        # re-reads what digestion would throw away — a read_file result is
        # single-line JSON, so a digest keeps only its first 300 chars).
        # They are already size-bounded by the file tools; keep verbatim.
        if content.startswith(
            ("Tool result (read_file):", "Tool result (list_files):")
        ):
            continue
        msg.content = _digest_message(msg)


def _compress_messages(
    messages: List[Any],
    tools: ResearchTools,
    total_prompt_tokens: int,
    context_total: int,
) -> None:
    """Summarize older tool results + history when cumulative prompt tokens
    exceed CONTEXT_COMPRESS_AT (default 80%) of the context window.
    Replaces old messages with a single summary so the run stays bounded.
    """
    if total_prompt_tokens < context_total * config.CONTEXT_COMPRESS_AT:
        return
    # Find the oldest non-system message index.
    oldest_idx = None
    for i, msg in enumerate(messages):
        if not isinstance(msg, SystemMessage):
            oldest_idx = i
            break
    if oldest_idx is None or oldest_idx >= len(messages) - 2:
        return
    # Keep the system prompt and the last 2 messages (most recent user + assistant).
    # Summarize everything in between.
    old_msgs = messages[oldest_idx : len(messages) - 2]
    if not old_msgs:
        return
    # Build a compact summary of the older messages.
    summary_text = _summarize_old_messages(old_msgs, tools)
    # Replace old messages with a single summary.
    del messages[oldest_idx : len(messages) - 2]
    messages.insert(oldest_idx, HumanMessage(content=summary_text))


def _summarize_old_messages(
    old_msgs: List[Any], tools: ResearchTools
) -> str:
    """Summarize older messages into a compact paragraph using the LLM."""
    # Collect the content of older messages as a single text block.
    parts: List[str] = []
    for msg in old_msgs:
        content = getattr(msg, "content", "")
        if isinstance(content, str):
            # Truncate very long tool results in the summary input.
            if content.startswith("Tool result ("):
                parts.append(content[: 500])
            else:
                parts.append(content[: 1000])
        else:
            parts.append(str(content)[: 500])
    combined = "\n".join(parts)
    if len(combined) > 8000:
        combined = combined[:8000]

    prompt = (
        "Summarize the following conversation and tool results in a few "
        "sentences. Include key facts, URLs, and any decisions made. "
        "Be concise.\n\n"
        f"{combined}"
    )
    try:
        from langchain_core.messages import HumanMessage as HM

        response = tools.llm.invoke([SystemMessage(content="Summarize the user's "
            "conversation and tool results briefly."), HM(content=prompt)])
        return getattr(response, "content", str(response))[: 2000]
    except Exception:
        return f"(earlier {len(old_msgs)} messages summarized)"


_FOLLOW_UP_START_RE = re.compile(
    r"^(?:and the|what about|how about|tell me more|what else|any more|"
    r"further|also|too|the same|similar|like that|regarding that|"
    r"on that|about that|for that)\b",
    re.IGNORECASE,
)
_DEICTIC_RE = re.compile(
    r"\b(?:it|its|it's|that|those|these|this|they|them|their|"
    r"he|she|him|her|his|above|earlier|previous|same|similar|"
    r"more|else|also|too)\b",
    re.IGNORECASE,
)


def _is_follow_up(query: str) -> bool:
    """Detect short/deictic follow-up questions that likely relate
    to prior research (e.g. 'and the price?', 'what about the
    specs?').  These should hit recall_memory before new searches.

    Standalone short questions ("Who is the president?") are not follow-ups;
    they must either open with a follow-up phrase or refer back deictically.
    """
    q = query.strip()
    if len(q) > 120:
        return False
    if _FOLLOW_UP_START_RE.search(q):
        return True
    return len(q) < 80 and bool(_DEICTIC_RE.search(q))


def _maybe_recall_memory(
    messages: List[Any],
    query: str,
    tools: ResearchTools,
) -> None:
    """Prepend memory recall results for short follow-up queries."""
    if not _is_follow_up(query):
        return
    try:
        results = memory.query_memory(tools, query, top_k=3)
    except Exception:
        return
    if not results:
        return
    parts = []
    for r in results:
        content = r.get("content", "")
        score = r.get("score", 0)
        parts.append(f"- {content} (relevance: {score:.2f})")
    summary = "Prior research context:\n" + "\n".join(parts)
    # Recalled text is derived from previously fetched pages: keep it
    # delimited as untrusted data like any other tool output. Insert it
    # after the prior conversation turns and before the current query.
    insert_at = max(len(messages) - 1, 1)
    messages.insert(
        insert_at, HumanMessage(content=security.wrap_untrusted(summary, "long-term memory"))
    )


def _execute_tool(
    name: str, args: Dict[str, Any], step: int
) -> tuple[str, Dict[str, Any], List[str], float]:
    """Execute a single tool call and return (name, result, errors, elapsed)."""
    started = time.perf_counter()
    entry = get_tool(name)
    if entry is None:
        return name, {"error": f"unknown tool: {name}"}, [f"step {step}: unknown tool {name}"], 0.0
    # Models sometimes copy arguments from a similar tool (e.g. read_file's
    # `limit` on write_file). Ignore keys the tool does not declare instead
    # of failing an otherwise valid call.
    allowed = {arg["name"] for arg in entry["schema"]}
    if any(key not in allowed for key in args):
        args = {key: value for key, value in args.items() if key in allowed}
    try:
        result = entry["fn"](**args)
        return name, result, [], time.perf_counter() - started
    except TypeError as exc:
        # Arg-name mismatch (e.g. model sent {"q": ...} instead of
        # {"query": ...}): if the tool has exactly ONE required parameter
        # and exactly one arg was provided under a different name, remap
        # and retry once.
        error: Exception = exc
        required = [a["name"] for a in entry["schema"] if a["required"] == "True"]
        if len(required) == 1 and len(args) == 1 and required[0] not in args:
            try:
                result = entry["fn"](**{required[0]: next(iter(args.values()))})
                return name, result, [], time.perf_counter() - started
            except Exception as retry_exc:
                error = retry_exc
        return name, {"error": f"bad arguments: {error}"}, [f"step {step}: {name} bad args: {error}"], time.perf_counter() - started
    except Exception as exc:
        return name, {"error": f"{type(exc).__name__}: {exc}"}, [f"step {step}: {name} failed: {exc}"], time.perf_counter() - started


def _slim_outputs(outputs: Dict[str, Any]) -> Dict[str, Any]:
    """Trim page text out of what is sent to LangSmith.

    ``steps`` holds the full body of every fetched page, which would make one
    trace hundreds of KB. The caller still gets the full result back; only the
    traced copy is reduced to a per-step preview.
    """
    result = outputs.get("output") if isinstance(outputs, dict) else None
    if not isinstance(result, dict) or "steps" not in result:
        return outputs
    slim = {key: value for key, value in result.items() if key != "steps"}
    slim["steps"] = [
        {
            "step": step.get("step"),
            "tool": step.get("tool"),
            "args": step.get("args"),
            "result": _preview(step.get("result"))[:500],
        }
        for step in result.get("steps", [])
    ]
    return {**outputs, "output": slim}


def _cap_initial_searches(
    calls: List[Dict[str, Any]], limit: int
) -> List[Dict[str, Any]]:
    """Drop duplicate/extra search calls from the first turn.

    Simple questions need 2-3 searches; without a cap a weak model keeps
    emitting 6-8 near-duplicates. Non-search calls are always kept.
    """
    kept: List[Dict[str, Any]] = []
    used = 0
    seen: set = set()

    def take(query: Any) -> bool:
        nonlocal used
        key = str(query or "").strip().lower()
        if not key or key in seen or used >= limit:
            return False
        seen.add(key)
        used += 1
        return True

    for call in calls:
        tool = call.get("tool")
        args = call.get("args") or {}
        if tool == "web_search":
            if take(args.get("query")):
                kept.append(call)
        elif tool == "web_search_batch":
            queries = [q for q in (args.get("queries") or []) if take(q)]
            if queries:
                kept.append({"tool": tool, "args": {**args, "queries": queries}})
        else:
            kept.append(call)
    return kept


def _is_error_result(result: Any) -> bool:
    """True when a tool result is a failure.

    Handles both the conventional ``{"error": ...}`` dict and a list result
    whose every item is an error (a batch search where all queries failed).
    """
    if isinstance(result, dict):
        return "error" in result
    if isinstance(result, list):
        return not result or all(
            isinstance(item, dict) and "error" in item for item in result
        )
    return False


def _search_result_groups(name: str, result: Any) -> List[List[Dict[str, Any]]]:
    """Split a search tool result into per-query lists for auto-fetch.

    ``web_search_batch`` flattens results from several queries into one list
    tagged with ``query``; grouping keeps the top-N slice per query instead
    of spending the whole fetch budget on the first query.
    """
    if not isinstance(result, list):
        return []
    if name == "web_search":
        return [result]
    if name == "web_search_batch":
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for item in result:
            if isinstance(item, dict):
                groups.setdefault(str(item.get("query") or ""), []).append(item)
        return list(groups.values())
    return []


def _final_telemetry(
    info: Optional[Dict[str, Any]], run_elapsed: float
) -> Dict[str, Any]:
    """Per-response generation telemetry from the final answering LLM call."""
    if not info:
        return {
            "ttft": 0.0,
            "tokens_per_second": 0.0,
            "output_tokens": 0,
            "prompt_tokens": 0,
            "llm_elapsed": 0.0,
            "run_elapsed": round(run_elapsed, 2),
        }
    total_tokens = int(info.get("tokens", 0) or 0)
    prompt_tokens = int(info.get("prompt_tokens", 0) or 0)
    output_tokens = int(info.get("completion_tokens", 0) or 0)
    if output_tokens <= 0:
        output_tokens = max(total_tokens - prompt_tokens, 0)
    elapsed = float(info.get("elapsed", 0.0) or 0.0)
    ttft = float(info.get("ttft", 0.0) or 0.0)
    gen_time = float(info.get("generation_time", 0.0) or 0.0)
    if gen_time <= 0:
        gen_time = max(elapsed - ttft, 0.0)
    tokens_per_second = logutil.tokens_per_second(
        output_tokens, gen_time, elapsed, ttft
    )
    return {
        "ttft": round(ttft, 3),
        "tokens_per_second": round(tokens_per_second, 2),
        "output_tokens": output_tokens,
        "prompt_tokens": prompt_tokens,
        "generation_time": round(gen_time, 3),
        "llm_elapsed": round(elapsed, 3),
        "run_elapsed": round(run_elapsed, 2),
    }


def _with_highlight_fallback(
    url: str, result: Any, highlights: Dict[str, str]
) -> Any:
    """Replace an empty/error fetch with the search provider's passages."""
    if (
        isinstance(result, dict)
        and "error" in result
        and highlights.get(url)
    ):
        return {
            "url": url,
            "title": "search highlights",
            "text": highlights[url],
            "source": "search-highlights",
        }
    return result


def _count_search_queries(calls: List[Dict[str, Any]]) -> int:
    total = 0
    for call in calls:
        args = call.get("args") or {}
        if call.get("tool") == "web_search":
            total += 1
        elif call.get("tool") == "web_search_batch":
            total += len(args.get("queries") or [])
    return total


def _messages_for_traffic(messages: List[Any]) -> List[Dict[str, str]]:
    return [
        {"role": type(msg).__name__, "content": str(getattr(msg, "content", msg))}
        for msg in messages
    ]


@traceable(run_type="chain", name="agent.run", process_outputs=_slim_outputs)
def run(
    query: str,
    tools: Optional[ResearchTools] = None,
    max_steps: int = config.MAX_AGENT_STEPS,
    verbose: bool = True,
    history: Optional[ConversationMemory] = None,
    stream_final: Optional[bool] = None,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run the agent loop on ``query`` and return a result dict.

    ``history`` is an optional ``ConversationMemory`` whose previous
    turns are prepended to the message list so the model sees context.
    ``on_event`` receives progress events (reasoning/text deltas and tool
    start/result events) for streaming UIs.
    """
    def _emit(event: Dict[str, Any]) -> None:
        if on_event is not None:
            try:
                on_event(event)
            except Exception:
                pass

    tools = tools or build_tools()
    init_tools(tools)
    stream_final = config.STREAM_FINAL if stream_final is None else stream_final

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(query.encode("utf-8")).hexdigest()[:10]
    log_path = log_dir / f"run_{digest}.log"
    logutil.set_log_file(str(log_path))
    traffic.start(digest)
    traffic.log(
        "run_start",
        query=query,
        model=config.LLM_MODEL,
        backend=config.LLM_BACKEND,
        stream_final=stream_final,
        history=history is not None,
    )

    logutil._print(logutil.header(f"Query: {query}"))

    messages: List[Any] = [
        SystemMessage(
            content=llm.build_system_prompt(
                build_catalog(), sources.sources_note(query)
            )
        ),
    ]
    if history is not None:
        messages.extend(history.messages())
    messages.append(HumanMessage(content=query.strip()))

    # M2: Memory-first follow-ups — prepend memory recall for
    # short/deictic follow-up questions.
    _maybe_recall_memory(messages, query.strip(), tools)

    steps: List[Dict[str, Any]] = []
    errors: List[str] = []
    answer = ""
    answer_streamed = False
    final_info: Optional[Dict[str, Any]] = None
    total_tokens = 0
    total_prompt_tokens = 0
    last_prompt_tokens = 0
    total_time = 0.0
    total_gen_time = 0.0
    total_tool_time = 0.0
    total_fetch_time = 0.0
    context_total = config.LLM_NUM_CTX
    consecutive_error_steps = 0
    # Rounds that returned real research material; used by the relaxed
    # ending condition below to stop once research is done.
    research_rounds = 0
    # Track domains that consistently fail extraction so we
    # can skip them in future auto-fetches within this run.
    failed_domains: set = set()
    # Domains that fit the topic of this query; fetched before the generic
    # preferred list (see research_agent/sources.py).
    topic_domains = sources.topic_domains(query)

    for step in range(1, max_steps + 1):
        # Reset per step: the circuit breaker below reads these, and stale
        # values from the previous step would count one failed wave twice.
        auto_urls: List[str] = []
        auto_results: List[tuple[str, Any]] = []
        auto_highlights: Dict[str, str] = {}
        wave2_pool: List[str] = []
        # Relaxed ending: once enough successful research rounds have been
        # logged, don't let the model open yet another research round — it
        # ends the loop by writing the answer, instead of grinding through
        # every step and dying as "stopped after N steps without a final
        # answer" (the model rarely calls final_answer on its own).
        # The last step always finalizes too: reserve it for the answer so
        # a run that spent its steps on tool work (e.g. writing and
        # verifying a file) still ends with a user-visible reply.
        if research_rounds >= config.RESEARCH_ROUND_LIMIT or step == max_steps:
            messages.append(HumanMessage(content=config.AGENT_FINALIZE))
            traffic.log(
                "llm_request", step=step, mode="finalize", stream=stream_final,
                messages=_messages_for_traffic(messages),
            )
            try:
                text, calls, info = llm.chat(
                    messages, tools.llm, stream_final=stream_final, on_event=_emit
                )
            except Exception as exc:
                errors.append(f"step {step}: llm call failed: {type(exc).__name__}: {exc}")
                logutil._print(logutil.error(f"llm call failed: {exc}"))
                break
            traffic.log(
                "llm_response", step=step, mode="finalize", text=text,
                calls=calls, info=info,
            )
            llm_time = info["elapsed"]
            total_time += llm_time
            total_tokens += info["tokens"]
            total_prompt_tokens += info["prompt_tokens"]
            last_prompt_tokens = info["prompt_tokens"]
            total_gen_time += max(
                float(info.get("generation_time", 0.0))
                or (info["elapsed"] - info.get("ttft", 0.0)),
                0.0,
            )
            # The model may repeat its prose answer inside a
            # {"final_answer": ...} block; prefer that payload when present.
            answer = llm.extract_final_answer(text) or (
                text if not calls else _strip_tool_call(text)
            )
            if not answer.strip():
                errors.append(f"step {step}: finalize step produced no answer")
            answer_streamed = bool(info.get("streamed"))
            final_info = info
            steps.append({"step": step, "tool": None, "answer": answer})
            if verbose:
                preview = "(streamed above)" if answer_streamed else answer
                logutil._print(logutil.tool_step(step, "final(text)", preview))
            break

        step_started = time.perf_counter()
        llm_time = 0.0
        tool_time = 0.0
        fetch_time = 0.0
        traffic.log(
            "llm_request", step=step, mode="tool", stream=stream_final,
            messages=_messages_for_traffic(messages),
        )
        try:
            text, calls, info = llm.chat(
                messages, tools.llm, stream_final=stream_final, on_event=_emit
            )
        except Exception as exc:
            # Timeout / connection failure: fail the run fast instead of
            # hanging (the openai client's internal retries already ran).
            errors.append(f"step {step}: llm call failed: {type(exc).__name__}: {exc}")
            logutil._print(logutil.error(f"llm call failed: {exc}"))
            break
        traffic.log(
            "llm_response", step=step, mode="tool", text=text,
            calls=calls, info=info,
        )
        llm_time = info["elapsed"]
        total_time += llm_time
        total_tokens += info["tokens"]
        total_prompt_tokens += info["prompt_tokens"]
        last_prompt_tokens = info["prompt_tokens"]
        total_gen_time += max(
            float(info.get("generation_time", 0.0))
            or (info["elapsed"] - info.get("ttft", 0.0)),
            0.0,
        )

        # Nudge retry once on empty/degenerate output (HLD §13.16 pattern).
        if not text.strip() and not calls:
            _nudge = (
                "You repeated the same reasoning several times and were cut "
                "off before answering. Do not deliberate further: immediately "
                "emit the next tool call or the final answer."
                if info.get("reasoning_loop")
                else config.AGENT_NUDGE
            )
            messages.append(HumanMessage(content=_nudge))
            traffic.log(
                "llm_request", step=step, mode="nudge", stream=stream_final,
                messages=_messages_for_traffic(messages),
            )
            try:
                text, nudge_calls, nudge_info = llm.chat(
                    messages, tools.llm, stream_final=stream_final, on_event=_emit
                )
            except Exception as exc:
                errors.append(f"step {step}: llm call failed: {type(exc).__name__}: {exc}")
                logutil._print(logutil.error(f"llm call failed: {exc}"))
                break
            traffic.log(
                "llm_response", step=step, mode="nudge", text=text,
                calls=nudge_calls, info=nudge_info,
            )
            nudge_llm_time = nudge_info["elapsed"]
            llm_time += nudge_llm_time
            total_time += nudge_llm_time
            total_tokens += nudge_info["tokens"]
            total_prompt_tokens += nudge_info["prompt_tokens"]
            last_prompt_tokens = nudge_info["prompt_tokens"]
            total_gen_time += max(
                float(nudge_info.get("generation_time", 0.0))
                or (nudge_info["elapsed"] - nudge_info.get("ttft", 0.0)),
                0.0,
            )
            if not text.strip() and not nudge_calls:
                errors.append(f"step {step}: empty model output after nudge")
                break
            calls = nudge_calls
            info = nudge_info

        if step == 1 and calls:
            before = _count_search_queries(calls)
            calls = _cap_initial_searches(calls, config.MAX_INITIAL_SEARCHES)
            trimmed = before - _count_search_queries(calls)
            if trimmed and verbose:
                logutil._print(
                    logutil.dim(f"  trimmed {trimmed} extra/duplicate search(es)")
                )

        if not calls:
            if _looks_like_failed_tool_call(text):
                consecutive_error_steps += 1
                errors.append(f"step {step}: truncated/unparseable tool call")
                logutil._print(
                    logutil.error("tool call was incomplete — not executed")
                )
                messages.append(AIMessage(content=text))
                messages.append(
                    HumanMessage(
                        content=(
                            "Tool result (error): your previous reply looked like a "
                            "tool call but was incomplete or malformed and was NOT "
                            "executed (truncated by the output budget, or invalid "
                            "JSON escaping). "
                            "Retry with a complete, valid JSON payload in exactly "
                            "this format: ```json {\"tool\": \"<name>\", \"args\": {...}} ``` "
                            "Do not use XML <tool_call> tags."
                        ),
                        additional_kwargs={"step": step},
                    )
                )
                if consecutive_error_steps >= 2:
                    errors.append(
                        f"step {step}: stopped: repeated truncated tool calls"
                    )
                    break
                continue
            # No tool call: treat the text as the final answer. If the model
            # also emitted a {"final_answer": ...} block, prefer that payload
            # so the answer is not duplicated by the surrounding prose.
            answer = llm.extract_final_answer(text) or text
            answer_streamed = bool(info.get("streamed"))
            final_info = info
            steps.append({"step": step, "tool": None, "answer": answer})
            if verbose:
                preview = "(streamed above)" if answer_streamed else text
                logutil._print(logutil.tool_step(step, "final(text)", preview))
            break

        for call in calls:
            _emit({
                "type": "tool_start",
                "step": step,
                "tool": call.get("tool"),
                "args": call.get("args"),
            })

        # Execute all tool calls in parallel, keeping results aligned with
        # the calls (several calls to the same tool must not overwrite).
        # tool_time is WALL time for the whole parallel batch, so it sums
        # consistently with llm_time/fetch_time/total (the sum of the
        # individual tool runtimes overcounds and breaks the totals).
        tool_batch_started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=min(len(calls), config.FETCH_CONCURRENCY)) as executor:
            futures = [
                # Each submit gets its own context copy: tracing context lives
                # in contextvars, which a worker thread does not inherit, and
                # one Context cannot be entered by two threads at once.
                executor.submit(
                    contextvars.copy_context().run,
                    _execute_tool,
                    call["tool"],
                    call["args"],
                    step,
                )
                for call in calls
            ]
            executed = [future.result() for future in futures]
        tool_time += time.perf_counter() - tool_batch_started

        for call, (name, result, call_errors, elapsed) in zip(calls, executed):
            errors.extend(call_errors)
            traffic.log(
                "tool_result", step=step, tool=name, args=call.get("args"),
                result=result, elapsed=round(elapsed, 3), errors=call_errors,
            )
            _emit({
                "type": "tool_result",
                "step": step,
                "tool": name,
                "args": call.get("args"),
                "elapsed": round(elapsed, 3),
                "error": _is_error_result(result),
                "result": _preview(result)[:1500],
            })
            if verbose:
                _log_tool(step, name, result, elapsed)

        # A round with real content counts toward the research budget.
        if any(
            name in RESEARCH_TOOLS and not _is_error_result(result)
            for name, result, _, _ in executed
        ):
            research_rounds += 1

        # Circuit breaker: if every tool call errored for 2 consecutive
        # steps, the model is stuck producing invalid calls — fail fast
        # instead of burning steps until MAX_AGENT_STEPS.
        # Also trigger if every auto-fetch result errored (fetch failures
        # indicate the sources are unusable and more rounds won't help).
        # Evaluated after the auto-fetch waves below so fetch errors count.
        all_tool_errors = all(
            _is_error_result(result) for _, result, _, _ in executed
        )

        # Auto-fetch: pull the top URLs from any web_search results in
        # parallel, without another model round-trip (fast research path).
        fetched_urls: set = set()
        for call in calls:
            if call["tool"] == "fetch_page":
                fetched_urls.add(str(call["args"].get("url", "")))
            elif call["tool"] == "fetch_pages":
                for u in call["args"].get("urls") or []:
                    fetched_urls.add(str(u))
        from urllib.parse import urlparse

        def _skipped(url: str) -> bool:
            domain = urlparse(url).netloc.lower()
            return any(
                _domain_matches(domain, skip) for skip in config.AUTO_FETCH_SKIP_DOMAINS
            ) or domain in failed_domains

        for call, (name, result, _, _) in zip(calls, executed):
            for group in _search_result_groups(name, result):
                top = [i for i in group[: config.AUTO_FETCH_TOP_N] if isinstance(i, dict) and i.get("url")]
                if not top:
                    continue
                # Quality gate: if most top hits are skip-domains (YouTube,
                # social, …), this search has no fetchable content — skip it.
                if sum(1 for i in top if _skipped(i["url"])) > len(top) / 2:
                    if verbose:
                        logutil._print(logutil.dim("  auto-fetch skipped (low-quality results)"))
                    continue
                for item in top:
                    url = item["url"]
                    if _skipped(url):
                        continue
                    if (
                        url not in fetched_urls
                        and url not in auto_urls
                    ):
                        auto_urls.append(url)
                        auto_highlights.setdefault(
                            url, str(item.get("highlights") or "")
                        )
                # Reserve pool for the adaptive second wave: candidates beyond
                # this wave's top-N slice (wave 1 takes auto_urls above).
                for item in group[config.AUTO_FETCH_TOP_N :]:
                    if not (isinstance(item, dict) and item.get("url")):
                        continue
                    url = item["url"]
                    if (
                        not _skipped(url)
                        and url not in fetched_urls
                        and url not in auto_urls
                        and url not in wave2_pool
                    ):
                        wave2_pool.append(url)
                        auto_highlights.setdefault(
                            url, str(item.get("highlights") or "")
                        )
        # Fetch order: sources that fit the topic, then the generic preferred
        # list, then everything else.
        def _rank(url: str) -> int:
            domain = urlparse(url).netloc.lower()
            if any(_domain_matches(domain, topic) for topic in topic_domains):
                return 0
            return 1 if any(_domain_matches(domain, pref) for pref in config.PREFERRED_DOMAINS) else 2

        auto_urls.sort(key=lambda u: (_rank(u), u))
        # Anything trimmed by the cap stays available for wave 2.
        wave2_pool.extend(auto_urls[config.AUTO_FETCH_MAX_TOTAL :])
        auto_urls = auto_urls[: config.AUTO_FETCH_MAX_TOTAL]
        wave2_pool = sorted(
            set(wave2_pool) - set(auto_urls), key=lambda u: (_rank(u), u)
        )
        if auto_urls:
            fetch_fn = get_tool("fetch_page")
            if fetch_fn is not None:
                if verbose:
                    logutil._print(
                        logutil.dim(f"  auto-fetching {len(auto_urls)} top result(s)…")
                    )
                # Not a `with` block: shutdown(wait=False) so a hung fetch
                # thread can't block the run after we time it out.
                fetch_start = time.perf_counter()
                executor = ThreadPoolExecutor(
                    max_workers=min(len(auto_urls), config.FETCH_CONCURRENCY)
                )
                fetch_futures = {
                    executor.submit(
                        contextvars.copy_context().run, fetch_fn["fn"], url
                    ): url
                    for url in auto_urls
                }
                try:
                    for future, url in fetch_futures.items():
                        started_f = time.perf_counter()
                        try:
                            # Hard cap: trafilatura's own timeout is not always
                            # honored, so enforce one around the future.
                            res = future.result(timeout=config.REQUEST_TIMEOUT + 10)
                        except FuturesTimeoutError:
                            res = {"error": f"fetch timed out after {config.REQUEST_TIMEOUT + 10}s"}
                        except Exception as exc:
                            res = {"error": f"{type(exc).__name__}: {exc}"}
                        # If the page could not be fetched/extracted, use the
                        # search provider's extracted passages instead.
                        res = _with_highlight_fallback(url, res, auto_highlights)
                        auto_results.append((url, res))
                        # Track domains whose fetches consistently fail
                        # so we skip them in future waves.
                        if isinstance(res, dict) and "error" in res:
                            failed_domains.add(urlparse(url).netloc.lower())
                        traffic.log(
                            "fetch", step=step, url=url, result=res,
                            elapsed=round(time.perf_counter() - started_f, 3),
                        )
                        _emit({
                            "type": "tool_result",
                            "step": step,
                            "tool": "fetch_page(auto)",
                            "args": {"url": url},
                            "elapsed": round(time.perf_counter() - started_f, 3),
                            "error": _is_error_result(res),
                            "result": _preview(res)[:1500],
                        })
                        if verbose:
                            _log_tool(step, "fetch_page(auto)", res, time.perf_counter() - started_f)
                finally:
                    fetch_time += time.perf_counter() - fetch_start
                    executor.shutdown(wait=False, cancel_futures=True)

        # Adaptive fetch waves (S3): after the first wave, check whether
        # the fetched content looks thin (total chars / successful sources).
        # If thin and we haven't hit the max, fetch the next wave.
        if (
            auto_urls
            and wave2_pool
            and config.AUTO_FETCH_WAVE_THRESHOLD > 0
            and len(auto_results) < config.AUTO_FETCH_MAX_TOTAL
        ):
            total_chars = sum(
                len(r.get("text", ""))
                for _, r in auto_results
                if isinstance(r, dict) and "text" in r
            )
            successful = sum(1 for _, r in auto_results if isinstance(r, dict) and "text" in r)
            if (
                successful >= config.AUTO_FETCH_MIN_SUCCESSFUL
                and total_chars / max(successful, 1) < config.AUTO_FETCH_WAVE_THRESHOLD
            ):
                # Content looks thin — fetch more from the reserve pool
                # (search hits beyond wave 1's slice / candidates trimmed
                # by the cap), with the same hard timeout as wave 1.
                remaining = config.AUTO_FETCH_MAX_TOTAL - len(auto_results)
                batch_urls = [
                    u for u in wave2_pool if u not in {a[0] for a in auto_results}
                ][:remaining]
                if batch_urls and fetch_fn is not None:
                    if verbose:
                        logutil._print(
                            logutil.dim(
                                f"  adaptive wave: fetching {len(batch_urls)} more URL(s)…"
                            )
                        )
                    wave_start = time.perf_counter()
                    wave_executor = ThreadPoolExecutor(
                        max_workers=min(len(batch_urls), config.FETCH_CONCURRENCY)
                    )
                    wave_futures = {
                        wave_executor.submit(
                            contextvars.copy_context().run, fetch_fn["fn"], url
                        ): url
                        for url in batch_urls
                    }
                    try:
                        for future, url in wave_futures.items():
                            started_f = time.perf_counter()
                            try:
                                res = future.result(
                                    timeout=config.REQUEST_TIMEOUT + 10
                                )
                            except FuturesTimeoutError:
                                res = {
                                    "error": f"fetch timed out after {config.REQUEST_TIMEOUT + 10}s"
                                }
                            except Exception as exc:
                                res = {"error": f"{type(exc).__name__}: {exc}"}
                            res = _with_highlight_fallback(url, res, auto_highlights)
                            auto_results.append((url, res))
                            if isinstance(res, dict) and "error" in res:
                                failed_domains.add(urlparse(url).netloc.lower())
                            traffic.log(
                                "fetch", step=step, url=url, result=res,
                                elapsed=round(time.perf_counter() - started_f, 3),
                            )
                            if verbose:
                                _log_tool(
                                    step, "fetch_page(wave2)", res,
                                    time.perf_counter() - started_f,
                                )
                    finally:
                        fetch_time += time.perf_counter() - wave_start
                        wave_executor.shutdown(wait=False, cancel_futures=True)

        all_fetch_errors = bool(auto_results) and all(
            _is_error_result(res) for _, res in auto_results
        )
        if all_tool_errors or all_fetch_errors:
            consecutive_error_steps += 1
        else:
            consecutive_error_steps = 0
        if consecutive_error_steps >= 2:
            errors.append(f"step {step}: stopped: model repeatedly produced invalid tool calls or all fetches failed")
            logutil._print(logutil.error("stopped: model repeatedly produced invalid tool calls or all fetches failed"))
            break

        step_elapsed = time.perf_counter() - step_started
        total_tool_time += tool_time
        total_fetch_time += fetch_time
        if verbose:
            logutil._print(
                memtrack.step_footer(
                    step, llm_time, tool_time, fetch_time, step_elapsed,
                    len(calls), len(auto_results),
                    last_prompt_tokens, context_total,
                    last_prompt_tokens=last_prompt_tokens,
                )
            )

        # Add all results to messages and check for termination.
        has_final = False
        messages.append(AIMessage(content=text))
        for call, (name, result, _, _) in zip(calls, executed):
            args = call["args"]
            steps.append({"step": step, "tool": name, "args": args, "result": result})

            messages.append(
                HumanMessage(
                    content=(
                        f"Tool result ({name}):\n"
                        f"{security.wrap_untrusted(_for_message(result), name)}"
                    ),
                    additional_kwargs={"step": step},
                )
            )

            if name == "final_answer":
                answer = str(args.get("answer", result))
                has_final = True
            sentinel = _finalize.take_final_answer()
            if sentinel is not None:
                answer = sentinel
                has_final = True

        if auto_urls:
            pages = []
            for url, res in auto_results:
                steps.append(
                    {"step": step, "tool": "fetch_page", "args": {"url": url}, "result": res}
                )
                if isinstance(res, dict) and res.get("text"):
                    pages.append((url, res["text"]))
            # Only the passages that answer the query go into the prompt; the
            # full page text stays in `steps`. Falls back to the truncated
            # page when retrieval is off or the embedder fails.
            grouped = retrieve.passages(tools, query, pages)
            for url, res in auto_results:
                if url in grouped:
                    body = "\n\n".join(grouped[url])
                    label = f"fetch_page, passages retrieved for {url}"
                else:
                    body = _for_message(res)
                    label = f"fetch_page, auto-fetched for {url}"
                messages.append(
                    HumanMessage(
                        content=(
                            f"Tool result ({label}):\n"
                            f"{security.wrap_untrusted(body, url)}"
                        ),
                        additional_kwargs={"step": step},
                    )
                )

        _digest_old_messages(messages, step)

        # C1: Context compression — when cumulative prompt tokens exceed
        # CONTEXT_COMPRESS_AT (default 80%) of the window, summarize older messages.
        _compress_messages(messages, tools, total_prompt_tokens, context_total)

        if has_final:
            final_info = info
            break

    else:
        errors.append(f"stopped after {max_steps} steps without a final answer")

    if not answer and steps:
        # Fall back to the last model-text answer if the loop never
        # finalized. Never use a tool result: str(result_dict) presented
        # as the "answer" is garbage (e.g. a file-write receipt).
        for _s in reversed(steps):
            if _s.get("answer"):
                answer = str(_s["answer"])
                break

    references: List[Dict[str, Any]] = []
    references_block = ""
    if answer and config.CITATION_CHECK and not answer.lstrip().startswith("{"):
        try:
            answer, references, references_block = citations.finalize_answer(
                answer, steps
            )
        except Exception as exc:  # noqa: BLE001 - citations must not fail a run
            errors.append(f"citation check failed: {type(exc).__name__}: {exc}")

    context_used = last_prompt_tokens
    logutil._print(logutil.run_summary(
            total_steps=len(steps),
            total_time=total_time,
            total_tool_time=total_tool_time,
            total_fetch_time=total_fetch_time,
            total_tokens=total_tokens,
            prompt_tokens=total_prompt_tokens,
            context_used=context_used,
            context_total=context_total,
            errors=errors,
            gen_time=total_gen_time,
        )
    )
    logutil.log_only(logutil.agent(f"Answer: {answer}"))
    logutil.log_only(logutil.separator())
    run_elapsed = total_time + total_tool_time + total_fetch_time
    telemetry = _final_telemetry(final_info, run_elapsed)
    telemetry["context_used"] = last_prompt_tokens
    telemetry["context_total"] = context_total
    traffic.log(
        "run_end",
        answer=answer,
        errors=errors,
        references=references,
        tokens=total_tokens,
        prompt_tokens=total_prompt_tokens,
        last_prompt_tokens=last_prompt_tokens,
        telemetry=telemetry,
    )
    traffic.close()
    logutil.close_log()

    if history is not None and answer.strip():
        history.add(query, answer)

    # M1: Auto-remember research results — write a dated summary
    # of the final answer to Chroma so follow-up turns start from
    # memory instead of zero.
    if answer and any(
        s.get("tool") in ("web_search", "web_search_batch") for s in steps
    ):
        try:
            memory.add_to_memory(
                tools,
                answer,
                metadata={
                    "title": query,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )
        except Exception:
            pass

    return {
        "query": query,
        "answer": answer,
        "steps": steps,
        "errors": errors,
        "streamed": answer_streamed,
        "references": references,
        "references_block": references_block,
        "tokens": total_tokens,
        "prompt_tokens": total_prompt_tokens,
        "last_prompt_tokens": last_prompt_tokens,
        "context_used": last_prompt_tokens,
        "context_total": context_total,
        "model": config.LLM_MODEL,
        "elapsed": round(run_elapsed, 2),
        "telemetry": telemetry,
    }


__all__ = ["run", "TOOL_REGISTRY"]
