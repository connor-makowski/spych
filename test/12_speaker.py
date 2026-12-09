import pytest
from spych import Spych
from spych.speaker import Speaker
from spych.responders import BaseResponder, AgentResponse


class EchoResponder(BaseResponder):
    def respond(self, user_input: str) -> AgentResponse:
        return AgentResponse(
            response=f"Echo: {user_input}",
            summary=f"Heard: {user_input}",
            requires_user_feedback=False,
        )


# Instantiating a real backend loads (and on a cold cache downloads) model
# weights, which blows well past the 30s global pytest timeout.
@pytest.mark.timeout(600)
def test_speaker_and_echo_responder():
    try:
        speaker = Speaker()
        assert speaker is not None
    except (ImportError, NotImplementedError):
        pass

    try:
        kokoro = Speaker(voice="af_heart", backend="kokoro")
    except (ImportError, NotImplementedError):
        pass

    try:
        chatterbox = Speaker(voice="af_heart", backend="chatterbox")
    except (ImportError, NotImplementedError):
        pass

    spych_object = Spych(whisper_model="tiny.en")
    responder = EchoResponder(
        spych_object=spych_object,
        use_speaker=False,
        speaker_voice="am_michael",
    )

    # Verify parse_output handles valid JSON
    json_text = '{"response": "The sky is blue.", "summary": "Sky is blue.", "requires_user_feedback": false}'
    parsed = responder.parse_output(json_text)
    assert parsed.response == "The sky is blue."
    assert parsed.summary == "Sky is blue."
    assert parsed.requires_user_feedback is False

    # Verify parse_output falls back gracefully on invalid JSON
    fallback = responder.parse_output("not json at all")
    assert fallback.response == "not json at all"
    assert fallback.requires_user_feedback is False

    # Verify EchoResponder returns correct AgentResponse fields
    result = responder.respond("hello world")
    assert result.response == "Echo: hello world"
    assert result.summary == "Heard: hello world"
    assert result.requires_user_feedback is False


def test_speaker_async_init(monkeypatch):
    import threading
    import spych.speaker.backends as backends_mod

    gate = threading.Event()
    spoken: list[str] = []

    class FakeBackend:
        def speak(self, text: str) -> None:
            spoken.append(text)

    def slow_get_backend(
        speaker, voice, backend_name="", language_id="", quiet=False
    ):
        gate.wait(timeout=5)
        return FakeBackend()

    monkeypatch.setattr(backends_mod, "get_backend", slow_get_backend)

    # 1. async_init returns immediately without blocking on slow backend load
    speaker = Speaker(voice="af_heart", async_init=True)
    assert speaker.is_ready is False

    # Calling interrupt() before warmup finishes must be safe
    speaker.interrupt()

    # Queue speak_async before backend is ready; it should wait and then speak
    done = threading.Event()
    speaker.speak_async("hello async", on_complete=done.set)
    gate.set()
    assert done.wait(timeout=5)
    speaker.wait_for_speak()
    assert speaker.is_ready is True
    assert spoken == ["hello async"]

    # 2. Interrupting while waiting for warmup skips speaking stale text
    gate.clear()
    spoken.clear()
    speaker2 = Speaker(voice="af_heart", async_init=True)
    done2 = threading.Event()
    speaker2.speak_async("should be skipped", on_complete=done2.set)
    speaker2.interrupt()
    gate.set()
    assert done2.wait(timeout=5)
    assert spoken == []

    # 3. Errors during async init surface on wait_until_ready, but speak_async completes cleanly
    def failing_get_backend(
        speaker, voice, backend_name="", language_id="", quiet=False
    ):
        raise RuntimeError("backend boom")

    monkeypatch.setattr(backends_mod, "get_backend", failing_get_backend)
    speaker3 = Speaker(voice="af_heart", async_init=True)
    with pytest.raises(RuntimeError, match="backend boom"):
        speaker3.wait_until_ready()

    done3 = threading.Event()
    speaker3.speak_async("ignored", on_complete=done3.set)
    assert done3.wait(timeout=5)
    assert not speaker3.is_speaking()
