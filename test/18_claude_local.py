"""
Test 18: Claude Local responder (Claude Code SDK backed by local Ollama/Anthropic-compatible server).

Run via: pytest test/18_claude_local.py or nox
"""

import json
import os
from types import SimpleNamespace

import requests

from spych.agents import ClaudeLocalResponder, claude_local
from spych.agents.claude import LocalClaudeCodeSDKResponder
from spych.core import Spych
from spych.wake import _WakeTranscriber


def test_claude_local_env_and_isolation(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real-key")

    spych_obj = Spych(whisper_model="tiny.en")
    responder = ClaudeLocalResponder(
        spych_object=spych_obj,
        model="qwen4:latest",
        host="http://localhost:11434/",
        auth_token="ollama",
        use_speaker=False,
        new_session=True,
    )

    assert responder.name == "Claude Local"
    assert responder.model == "qwen4:latest"
    assert responder.host == "http://localhost:11434"
    assert responder.env == {
        "ANTHROPIC_BASE_URL": "http://localhost:11434",
        "ANTHROPIC_AUTH_TOKEN": "ollama",
        "ANTHROPIC_API_KEY": "",
        "ANTHROPIC_MODEL": "qwen4:latest",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen4:latest",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen4:latest",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen4:latest",
    }

    # Parent environment must remain untouched so regular Claude can run alongside it
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-real-key"

    cloud_responder = LocalClaudeCodeSDKResponder(
        spych_object=spych_obj,
        use_speaker=False,
        new_session=True,
    )
    assert cloud_responder.env is None
    assert cloud_responder.model is None


def test_claude_local_env_override():
    spych_obj = Spych(whisper_model="tiny.en")
    responder = ClaudeLocalResponder(
        spych_object=spych_obj,
        model="qwen4:latest",
        env={"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "32768"},
        use_speaker=False,
        new_session=True,
    )
    assert responder.env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "32768"
    assert responder.env["ANTHROPIC_MODEL"] == "qwen4:latest"


def test_claude_local_worker_payload(monkeypatch):
    import spych.agents.claude as claude_mod

    captured: dict = {}

    class FakeStream:
        def __init__(self, cmd, input_text=None, env=None):
            captured["cmd"] = cmd
            captured["payload"] = json.loads(input_text)
            self.stderr_lines = []
            self._events = iter(
                [
                    {
                        "type": "result",
                        "text": json.dumps(
                            {
                                "response": "Done locally.",
                                "summary": "Done locally.",
                                "requires_user_feedback": False,
                            }
                        ),
                    }
                ]
            )

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._events)

        def kill(self):
            pass

    monkeypatch.setattr(claude_mod, "StreamJsonCommand", FakeStream)

    spych_obj = Spych(whisper_model="tiny.en")
    responder = ClaudeLocalResponder(
        spych_object=spych_obj,
        model="qwen4:latest",
        host="http://127.0.0.1:11434",
        use_speaker=False,
        new_session=True,
    )
    res = responder.respond("List files")
    assert res.response == "Done locally."
    assert captured["payload"]["model"] == "qwen4:latest"
    assert (
        captured["payload"]["env"]["ANTHROPIC_BASE_URL"]
        == "http://127.0.0.1:11434"
    )
    assert captured["payload"]["env"]["ANTHROPIC_API_KEY"] == ""
    assert (
        captured["payload"]["env"]["ANTHROPIC_DEFAULT_HAIKU_MODEL"]
        == "qwen4:latest"
    )


def test_claude_local_healthcheck(monkeypatch):
    spych_obj = Spych(whisper_model="tiny.en")

    class FakeResp:
        def __init__(self, status_code=200, payload=None):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            if self._payload is None:
                raise ValueError("not json")
            return self._payload

    # 1. Exact model match
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, timeout=3: FakeResp(
            200, {"models": [{"name": "qwen4:latest"}]}
        ),
    )
    r = ClaudeLocalResponder(
        spych_object=spych_obj,
        model="qwen4:latest",
        use_speaker=False,
        new_session=True,
    )
    assert r.healthcheck() is True

    # 2. Tagless model name matches :latest
    r_tagless = ClaudeLocalResponder(
        spych_object=spych_obj,
        model="qwen4",
        use_speaker=False,
        new_session=True,
    )
    assert r_tagless.healthcheck() is True

    # 3. Model missing from Ollama
    r_missing = ClaudeLocalResponder(
        spych_object=spych_obj,
        model="missing-model:latest",
        use_speaker=False,
        new_session=True,
    )
    assert r_missing.healthcheck() is False

    # 4. Non-Ollama server (404 on /api/tags) still passes
    monkeypatch.setattr(
        requests, "get", lambda url, timeout=3: FakeResp(404, None)
    )
    assert r_missing.healthcheck() is True

    # 5. Server unreachable
    def _fail(url, timeout=3):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "get", _fail)
    assert r.healthcheck() is False


def test_claude_local_factory():
    orchestrator = claude_local(
        model="qwen4:latest",
        host="http://localhost:11434",
        use_speaker=False,
        spych_kwargs={"whisper_model": "tiny.en"},
        start=False,
    )
    assert orchestrator is not None
    assert len(orchestrator.entries) == 1
    entry = orchestrator.entries[0]
    assert isinstance(entry["responder"], ClaudeLocalResponder)
    assert entry["responder"].model == "qwen4:latest"
    assert "claude local" in entry["wake_words"]
    assert "local claude" in entry["wake_words"]


def test_wake_word_longest_match_prefers_local_claude():
    triggered: list[str] = []

    class FakeModel:
        def __init__(self, text: str):
            self._text = text

        def transcribe(self, audio_buffer, beam_size=1, initial_prompt=""):
            return [SimpleNamespace(text=self._text, no_speech_prob=0.0)], None

    class FakeWake:
        def __init__(self, text: str):
            # Register shorter "claude" BEFORE longer "local claude"
            self.wake_word_map = {
                "claude": lambda: None,
                "local claude": lambda: None,
                "claude local": lambda: None,
            }
            self.wake_model = FakeModel(text)
            self.no_speech_threshold = 0.25
            self.stop_event = SimpleNamespace(is_set=lambda: False)
            self.locked = False

        def wake(self, word: str):
            triggered.append(word)

    _WakeTranscriber(FakeWake("Hey local claude, fix this"))._check_buffer(
        [0] * 160
    )
    assert triggered == ["local claude"]

    triggered.clear()
    _WakeTranscriber(FakeWake("Hey claude, fix this"))._check_buffer([0] * 160)
    assert triggered == ["claude"]
