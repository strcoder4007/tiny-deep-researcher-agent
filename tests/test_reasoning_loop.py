"""Reasoning-loop guard in llm.chat(): repeated reasoning blocks abort early."""

import contextlib
import io

from research_agent import llm


class Chunk:
    def __init__(self, content="", reasoning=None, usage=False):
        self.content = content
        self.additional_kwargs = {"reasoning_content": reasoning} if reasoning else {}
        self.usage_metadata = (
            {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15} if usage else None
        )
        self.response_metadata = {}


class FakeLLM:
    def __init__(self, chunks):
        self._chunks = chunks
        self.consumed = 0

    def stream(self, messages):
        for c in self._chunks:
            self.consumed += 1
            yield c


BLOCK = "Let me add a mute indicator element that toggles in the HUD and also handle auto-pause on blur."


def _run(chunks):
    fake = FakeLLM(chunks)
    with contextlib.redirect_stdout(io.StringIO()):
        text, calls, info = llm.chat([], fake, stream_final=True)  # type: ignore[arg-type]
    return text, calls, info, fake


def test_repeated_reasoning_block_stops_generation():
    chunks = [Chunk(reasoning=BLOCK + "\n\n") for _ in range(5)]
    chunks += [Chunk(content="FINAL"), Chunk(usage=True)]
    text, calls, info, fake = _run(chunks)
    assert info["reasoning_loop"] is True
    assert text == ""  # stopped before any content was consumed
    assert fake.consumed < 5  # did not drain all repeated blocks


def test_varied_reasoning_does_not_trigger():
    chunks = [
        Chunk(reasoning="First planning paragraph about the canvas and the score display.\n\n"),
        Chunk(reasoning="Second different paragraph about snake movement and food spawning.\n\n"),
        Chunk(content="done"),
        Chunk(usage=True),
    ]
    text, calls, info, fake = _run(chunks)
    assert info["reasoning_loop"] is False
    assert text == "done"


def test_prose_before_tool_call_is_not_streamed():
    chunks = [
        Chunk(content="I'll rewrite the snake game with a completely different art style. "),
        Chunk(content='```json\n{"tool": "write_file", "args": {"path": "snake.html", "content": "<html>"}}\n```'),
        Chunk(usage=True),
    ]
    text, calls, info, fake = _run(chunks)
    assert calls and calls[0]["tool"] == "write_file"
    assert info["streamed"] is False


def test_estimated_usage_counts_reasoning_tokens():
    chunks = [
        Chunk(reasoning="Thinking through the answer carefully. " * 4),
        Chunk(content="The final answer is 42."),
    ]
    text, calls, info, fake = _run(chunks)
    assert text == "The final answer is 42."
    assert info["completion_tokens"] > 4
    assert info["tokens"] == info["prompt_tokens"] + info["completion_tokens"]
    assert info["generation_time"] >= 0.0
