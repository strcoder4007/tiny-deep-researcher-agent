from research_agent import config, llm, memtrack, selfinfo


def test_parse_nvidia_smi():
    info = selfinfo._parse_nvidia_smi("NVIDIA GeForce RTX 4070 Ti SUPER, 16376")
    assert info == {"name": "NVIDIA GeForce RTX 4070 Ti SUPER", "vram_mib": 16376}
    assert selfinfo._parse_nvidia_smi("garbage") is None


def test_format_self_knowledge():
    facts = {
        "model": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:Q2_0",
        "params_b": 27.0,
        "quant": "Q2_0",
        "num_ctx": 131072,
        "native_ctx": 262144,
        "max_tokens": 16384,
        "reasoning_effort": "medium",
        "weights_bytes": 7673194848,
        "kv_alloc_bytes": 4563402752,
        "gpu": {"name": "NVIDIA GeForce RTX 4070 Ti SUPER", "vram_mib": 16376},
        "backend": "llamacpp",
        "workspace": "workspace",
        "sandbox": False,
        "search_desc": "You.com search API (DuckDuckGo/Bing fallback)",
    }
    block = selfinfo._format_self_knowledge(facts)
    assert "27B parameters" in block
    assert "Q2_0" in block
    assert "131,072" in block and "262,144" in block
    assert "16,376 MiB" in block
    assert "4.2 GiB" in block  # 4352 MiB KV alloc at 128K q8_0
    assert "workspace" in block
    assert "run_python is NOT available" in block


def test_build_self_knowledge_uses_probes(monkeypatch):
    monkeypatch.setattr(memtrack, "_model_memory", lambda name: (7673194848, 34816))
    monkeypatch.setattr(selfinfo, "_server_native_ctx", lambda: 262144)
    monkeypatch.setattr(
        selfinfo, "_gpu_info", lambda: {"name": "FakeGPU X", "vram_mib": 16376}
    )
    monkeypatch.setattr(
        config, "LLM_MODEL", "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:Q2_0"
    )
    monkeypatch.setattr(config, "LLM_NUM_CTX", 131072)
    block = selfinfo.build_self_knowledge()
    assert "27B" in block
    assert "262,144" in block
    assert "FakeGPU X" in block
    assert "4.2 GiB" in block


def test_system_prompt_includes_self_block(monkeypatch):
    monkeypatch.setattr(selfinfo, "_server_native_ctx", lambda: None)
    monkeypatch.setattr(
        selfinfo, "_gpu_info", lambda: {"name": "FakeGPU X", "vram_mib": 8192}
    )
    prompt = llm.build_system_prompt("CATALOG")
    assert "About you and this machine" in prompt
    assert "CATALOG" in prompt
