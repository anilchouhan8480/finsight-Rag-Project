from finsight.config import Settings


def test_provider_api_key_is_read_from_the_env_file(tmp_path, monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / "settings.env"
    env_file.write_text("LLM_PROVIDER=groq\nGROQ_API_KEY=gsk-test\n", encoding="utf-8")
    settings = Settings(_env_file=env_file)
    assert settings.resolved_llm_api_key == "gsk-test"
    assert settings.resolved_llm_base_url == "https://api.groq.com/openai/v1"
    assert Settings(_env_file=None, llm_provider="ollama").resolved_llm_api_key == "not-needed"
