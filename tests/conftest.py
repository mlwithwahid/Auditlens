import pytest


@pytest.fixture(autouse=True)
def disable_dotenv_loading(monkeypatch):
    monkeypatch.setattr("core.llm.client.load_dotenv", lambda: None)
    monkeypatch.setattr("core.llm.gemini.load_dotenv", lambda: None)
