from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

from langsmith import uuid7

try:
    from langsmith import wait_for_all_tracers
except Exception:  # pragma: no cover - older langsmith
    wait_for_all_tracers = None

from . import config, logutil, report, security, traffic
from .agent import run
from .memory import ConversationMemory


EXAMPLE_QUERIES = [
    "I have a budget of $2,500 to build a local AI workstation for running 30B-70B quantized language models. Research the optimal CPU, GPU, RAM, motherboard, SSD, cooling, and power supply. Compare at least three complete builds, estimate real-world inference speeds, upgrade paths, energy consumption, and cost per token generated. Recommend the best value configuration for the next five years.",
    "What are the new open source llms released this week?",
    "Design a local-first AI coding assistant capable of serving 100 concurrent users on a single RTX 4090. Compare llama.cpp, SGLang, TensorRT-LLM, and ExLlamaV2, covering KV cache management, continuous batching, speculative decoding, memory usage, latency, throughput, and deployment architecture. End with a production-ready recommendation and implementation roadmap.",
    "Make an awesome snake game in html and save it in the workspace. It should be playable in a browser and have a high score leaderboard. The features should include: 1) a snake that grows when it eats food, 2) a scoring system, 3) increasing difficulty levels",
]


def _choose_query() -> str:
    print(logutil.header("Select a query or type your own:"))
    print("0) Custom query")
    for idx, q in enumerate(EXAMPLE_QUERIES, start=1):
        print(f"  {idx}) {logutil.dim(q)}")
    choice = input(logutil.user("> ")).strip()
    if choice and choice.isdigit() and 0 <= int(choice) <= len(EXAMPLE_QUERIES):
        idx = int(choice)
        if idx == 0:
            return input(logutil.user("Enter your query: ")).strip()
        return EXAMPLE_QUERIES[idx - 1]
    return choice


def _approve_execution(tool_name: str, tool_args: dict) -> bool:
    """Interactive approval prompt for sandbox code execution."""
    if config.SANDBOX_APPROVAL != "ask":
        return True
    if logutil.is_quiet() or not sys.stdin.isatty():
        return False
    detail = tool_args.get("code") if tool_name == "run_python" else tool_args.get("command")
    print()
    print(logutil.yellow(f"Approval required: {tool_name}"))
    print(detail or tool_args)
    try:
        answer = input(logutil.user("Allow execution? [y/N]: "))
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes")


def _run_once(
    query: str,
    args: argparse.Namespace,
    history: Optional[ConversationMemory] = None,
):
    quiet = bool(args.json)
    if quiet:
        logutil.set_quiet(True)
    approval_token = security.set_approval_handler(_approve_execution)
    try:
        result = run(
            query=query,
            max_steps=args.max_steps,
            verbose=not quiet,
            history=history,
            stream_final=False if (args.no_stream or args.json) else None,
        )
    finally:
        security.reset_approval_handler(approval_token)
        if quiet:
            logutil.set_quiet(False)

    report_path = None
    if args.report is not None:
        report_path = report.write_report(result, args.report or None)
    return result, report_path


def _print_result(
    result: dict, as_json: bool, report_path=None
) -> None:
    if as_json:
        payload = {
            "query": result.get("query"),
            "answer": result.get("answer"),
            "errors": result.get("errors") or [],
            "streamed": bool(result.get("streamed")),
            "references": result.get("references") or [],
            "model": result.get("model"),
            "elapsed": result.get("elapsed"),
            "tokens": result.get("tokens"),
            "report": str(report_path) if report_path else None,
            "steps": [
                {"step": s.get("step"), "tool": s.get("tool"), "args": s.get("args")}
                for s in (result.get("steps") or [])
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if not result.get("streamed") and result.get("answer"):
        print()
        print(logutil.agent(""))
        print(logutil.cyan(result.get("answer", "")))
    elif result.get("references_block"):
        # The answer was streamed live; only the appended references remain.
        print()
        print(logutil.cyan(result["references_block"]))

    errors = result.get("errors") or []
    if errors:
        print()
        print(logutil.error(f"Errors ({len(errors)}):"))
        for err in errors:
            print(f"  {logutil.error(err)}")
    if report_path:
        print(logutil.dim(f"  report: {report_path}"))
    print(logutil.separator())


def _finish() -> None:
    if wait_for_all_tracers is not None:
        try:
            wait_for_all_tracers()
        except Exception:
            pass


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="research_agent",
        description="Local tool-calling research agent.",
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Query to run once (omit for the interactive REPL).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the result as JSON (non-interactive; disables streaming).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=config.MAX_AGENT_STEPS,
        help=f"Maximum tool-call turns (default {config.MAX_AGENT_STEPS}).",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Buffer the final answer instead of streaming it.",
    )
    parser.add_argument(
        "--report",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="Write a markdown report (default: workspace/<slug>-<time>.md).",
    )
    args = parser.parse_args(argv)
    if args.json and not args.query:
        parser.error("--json requires a query")

    if args.query:
        query = " ".join(args.query).strip()
        try:
            result, report_path = _run_once(query, args)
        except Exception as exc:
            print(
                logutil.error(f"error: {type(exc).__name__}: {exc}"),
                file=sys.stderr,
            )
            _finish()
            return 1
        _print_result(result, args.json, report_path)
        _finish()
        return 0

    history = ConversationMemory()
    # One thread per REPL session, so LangSmith groups every turn of this
    # conversation together. Harmless when tracing is off.
    thread_id = str(uuid7())
    print(logutil.header("Tiny Deep Researcher"))
    print(logutil.dim("  conversational mode — type 'quit' to exit"))
    print(logutil.separator())
    turn = 0
    while True:
        try:
            if turn == 0:
                query = _choose_query()
            else:
                query = input(logutil.user("> ")).strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            _finish()
            return 0
        if not query or query.lower() in ("quit", "exit", "q"):
            print(logutil.dim("Goodbye."))
            _finish()
            return 0
        turn += 1
        try:
            result, report_path = _run_once(query, args, history)
        except KeyboardInterrupt:
            traffic.close()
            logutil.close_log()
            print(logutil.dim("\ninterrupted — session kept, type your next query"))
            continue
        except Exception as exc:
            traffic.close()
            logutil.close_log()
            print(
                logutil.error(
                    f"error: {type(exc).__name__}: {exc} — session kept"
                )
            )
            continue
        _print_result(result, False, report_path)


if __name__ == "__main__":
    sys.exit(main())
