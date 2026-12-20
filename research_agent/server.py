"""Local HTTP streaming API for the separate assistant-ui frontend.

Start with::

    .venv/bin/python -m research_agent.server

The UI (a separate assistant-ui Next.js repo) posts the full conversation to
``POST /api/chat`` and consumes newline-delimited JSON events:

    {"type": "start", "model": "..."}
    {"type": "reasoning", "delta": "..."}
    {"type": "text", "delta": "..."}
    {"type": "tool_start", "step": 1, "tool": "...", "args": {...}}
    {"type": "tool_result", "step": 1, "tool": "...", "error": false, ...}
    {"type": "final", "answer": "...", "references": [...], "context": {"used": 1920, "total": 131072}, "telemetry": {...}, ...}
    {"type": "error", "message": "..."}

Runs are serialized: the agent's logging/traffic/final-answer state is
process-global, so concurrent runs would interfere with each other.
"""
from __future__ import annotations

import json
import queue
import threading
import uuid
from typing import Any, Dict, List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import agent, config, logutil, security
from .memory import ConversationMemory

app = FastAPI(title="Tiny Deep Researcher API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.API_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_run_lock = threading.Lock()
_approvals_lock = threading.Lock()
# approval id -> (event, {"approved": bool})
_pending_approvals: Dict[str, Tuple[threading.Event, Dict[str, bool]]] = {}


class ChatMessage(BaseModel):
    role: str
    text: str = ""


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(default_factory=list)
    max_steps: Optional[int] = None


class ApprovalDecision(BaseModel):
    approved: bool


def _history_and_query(
    messages: List[ChatMessage],
) -> Tuple[Optional[ConversationMemory], str]:
    """Build a ConversationMemory from prior messages; return (history, query)."""
    last_user = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "user":
            last_user = i
            break
    if last_user is None:
        return None, ""
    history = ConversationMemory()
    pending_user: Optional[str] = None
    for message in messages[:last_user]:
        if message.role == "user":
            pending_user = message.text
        elif message.role == "assistant" and pending_user is not None:
            if message.text.strip():
                history.add(pending_user, message.text)
            pending_user = None
    return history, messages[last_user].text.strip()


def _ndjson(event: Dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False, default=str) + "\n"


def _chat_stream(request: ChatRequest):
    history, query = _history_and_query(request.messages)
    if not query:
        raise HTTPException(status_code=400, detail="no user message in request")

    events: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
    outcome: Dict[str, Any] = {}

    def on_event(event: Dict[str, Any]) -> None:
        events.put(event)

    def approval_handler(tool_name: str, tool_args: Dict[str, Any]) -> bool:
        if config.SANDBOX_APPROVAL != "ask":
            return True
        approval_id = uuid.uuid4().hex
        decision_event = threading.Event()
        decision = {"approved": False}
        with _approvals_lock:
            _pending_approvals[approval_id] = (decision_event, decision)
        on_event(
            {
                "type": "approval_request",
                "id": approval_id,
                "tool": tool_name,
                "args": tool_args,
            }
        )
        decided = decision_event.wait(timeout=config.SANDBOX_APPROVAL_TIMEOUT)
        with _approvals_lock:
            _pending_approvals.pop(approval_id, None)
        return bool(decided and decision.get("approved"))

    def worker() -> None:
        with _run_lock:
            previous_quiet = logutil.is_quiet()
            logutil.set_quiet(True)
            approval_token = security.set_approval_handler(approval_handler)
            try:
                outcome["result"] = agent.run(
                    query=query,
                    max_steps=(
                        request.max_steps
                        if request.max_steps is not None
                        else config.MAX_AGENT_STEPS
                    ),
                    verbose=False,
                    history=history,
                    stream_final=True,
                    on_event=on_event,
                )
            except Exception as exc:  # noqa: BLE001 - report to the UI
                outcome["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                security.reset_approval_handler(approval_token)
                logutil.set_quiet(previous_quiet)
                events.put(None)

    def generate():
        yield _ndjson({"type": "start", "model": config.LLM_MODEL})
        while True:
            event = events.get()
            if event is None:
                break
            yield _ndjson(event)
        if "result" in outcome:
            result = outcome["result"]
            yield _ndjson(
                {
                    "type": "final",
                    "answer": result.get("answer", ""),
                    "references": result.get("references", []),
                    "errors": result.get("errors", []),
                    "tokens": result.get("tokens", 0),
                    "elapsed": result.get("elapsed", 0),
                    "context": {
                        "used": result.get(
                            "context_used", result.get("last_prompt_tokens", 0)
                        ),
                        "total": result.get("context_total", config.LLM_NUM_CTX),
                    },
                    "telemetry": result.get("telemetry") or {},
                }
            )
        else:
            yield _ndjson(
                {"type": "error", "message": outcome.get("error", "agent run failed")}
            )

    threading.Thread(target=worker, daemon=True).start()
    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "model": config.LLM_MODEL}


@app.post("/api/approvals/{approval_id}")
def decide_approval(approval_id: str, decision: ApprovalDecision) -> Dict[str, Any]:
    with _approvals_lock:
        pending = _pending_approvals.get(approval_id)
    if pending is None:
        raise HTTPException(status_code=404, detail="approval request not found or expired")
    decision_event, box = pending
    box["approved"] = bool(decision.approved)
    decision_event.set()
    return {"ok": True, "approved": box["approved"]}


@app.post("/api/chat")
def chat(request: ChatRequest):
    return _chat_stream(request)


def main() -> None:
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)


if __name__ == "__main__":
    main()
