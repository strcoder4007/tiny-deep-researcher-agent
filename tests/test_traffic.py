import json

from research_agent import config, traffic


def test_traffic_log_writes_clipped_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRAFFIC_LOG", True)
    monkeypatch.setattr(config, "TRAFFIC_LOG_DIR", tmp_path)
    monkeypatch.setattr(config, "TRAFFIC_MAX_CHARS", 10)
    try:
        path = traffic.start("run42")
        assert path is not None
        traffic.log("run_start", run_id="run42")
        traffic.log("llm_response", text="x" * 50, step=1)
        traffic.close()
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        assert lines[0]["kind"] == "run_start"
        assert lines[1]["text"] == "xxxxxxxxxx…[+40 chars]"
        assert lines[1]["step"] == 1
    finally:
        traffic.close()
