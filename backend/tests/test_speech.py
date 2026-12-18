"""Voice tests with the Gnani API mocked: no key is read from the real .env and no network call is made."""
import asyncio
import json
import uuid

import httpx
import pytest

from backend import adapter as A
from backend import chat as C
from backend import speech as V

WAV = b"RIFF" + b"\x00" * 100


@pytest.fixture
def env(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("GNANI_API_KEY=secret-gnani\nGNANI_STT_MODEL=prisma-v3.0\nGNANI_TTS_MODEL=timbre-v3.0\nGNANI_TTS_VOICE=Shivani\n")
    monkeypatch.setattr(C, "ENV_FILE", f)
    for k in list(__import__("os").environ):
        if k.startswith("GNANI_"):
            monkeypatch.delenv(k)
    monkeypatch.setattr(V, "MIN_GAP_S", 0)
    return f


def session():
    return A.get_session("voice" + uuid.uuid4().hex[:12])


def mock(monkeypatch, handler):
    monkeypatch.setattr(V, "_transport", httpx.MockTransport(handler))


def stt(wav=WAV, lang="en-IN"):
    return asyncio.run(V.transcribe(wav, lang))


def test_stt_sends_key_header_multipart_and_returns_text(env, monkeypatch):
    seen = {}

    def handler(req):
        seen.update(headers=dict(req.headers), body=req.content)
        return httpx.Response(200, json={"success": True, "transcript": " what is K562? "})
    mock(monkeypatch, handler)
    out = stt()
    assert out == {"text": "what is K562?"}
    assert seen["headers"]["x-api-key-id"] == "secret-gnani" and seen["headers"]["content-type"].startswith("multipart/form-data")
    assert b'name="audio_file"' in seen["body"] and b"prisma-v3.0" in seen["body"] and b"keyterms" in seen["body"]
    assert "secret-gnani" not in json.dumps(out)


def test_hindi_on_v3_allows_code_mixing(env, monkeypatch):
    seen = {}
    mock(monkeypatch, lambda req: (seen.update(body=req.content), httpx.Response(200, json={"transcript": "x"}))[1])
    stt(lang="hi-IN")
    assert b"hi-IN,en-IN" in seen["body"]


def test_stt_input_validation(env, monkeypatch):
    mock(monkeypatch, lambda req: httpx.Response(200, json={"transcript": "x"}))
    for wav in (b"", b"notawav", b"RIFF" + b"\x00" * (V.MAX_AUDIO_BYTES + 1)):
        with pytest.raises(ValueError):
            stt(wav)
    with pytest.raises(ValueError):
        stt(lang="fr-FR")


def test_rate_limit_is_retried_once_then_reported_kindly(env, monkeypatch):
    n = []

    def once(req):
        n.append(1)
        return httpx.Response(429, json={"detail": {"error_code": "RATE_LIMITED"}}) if len(n) == 1 else httpx.Response(200, json={"transcript": "ok"})
    mock(monkeypatch, once)
    assert stt()["text"] == "ok" and len(n) == 2
    mock(monkeypatch, lambda req: httpx.Response(429))
    with pytest.raises(C.ChatError) as e:
        stt()
    assert e.value.status == 503 and "busy" in str(e.value).lower()


def test_api_errors_never_leak_the_key(env, monkeypatch):
    mock(monkeypatch, lambda req: httpx.Response(401, json={"detail": {"error_code": "INVALID_API_KEY", "message": "bad key secret-gnani"}}))
    with pytest.raises(C.ChatError) as e:
        stt()
    assert "secret-gnani" not in str(e.value)
    mock(monkeypatch, lambda req: httpx.Response(400, json={"success": False, "message": "voice not in model", "status_code": 400}))
    with pytest.raises(C.ChatError) as e:
        asyncio.run(V.synthesize(_with_reply("hello"), "hello", "en-IN"))
    assert e.value.status == 400 and "voice not in model" in str(e.value)


def test_unconfigured_voice_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ENV_FILE", tmp_path / "none.env")
    for k in list(__import__("os").environ):
        if k.startswith("GNANI_"):
            monkeypatch.delenv(k)
    with pytest.raises(C.ChatError) as e:
        stt()
    assert e.value.status == 503 and "GNANI" not in str(e.value)


def _with_reply(text):
    s = session()
    C.remember_reply(s, text)
    return s


def test_only_assistant_replies_can_be_read_aloud(env, monkeypatch):
    mock(monkeypatch, lambda req: httpx.Response(200, content=b"ID3audio", headers={"content-type": "audio/mpeg"}))
    with pytest.raises(ValueError):
        asyncio.run(V.synthesize(session(), "read this arbitrary text", "en-IN"))


def test_tts_request_shape_and_markdown_is_removed(env, monkeypatch):
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content), key=req.headers["x-api-key-id"])
        return httpx.Response(200, content=b"ID3audio")
    mock(monkeypatch, handler)
    reply = "**Short answer:** no.\n- First point\n- Second point"
    audio, mime = asyncio.run(V.synthesize(_with_reply(reply), reply, "hi-IN"))
    assert audio == b"ID3audio" and mime == "audio/mpeg" and seen["key"] == "secret-gnani"
    assert seen["model"] == "timbre-v3.0" and seen["voice"] == "Shivani" and seen["language"] == "hi-IN"
    assert seen["audio_config"]["container"] == "mp3" and "**" not in seen["text"] and "- " not in seen["text"]
    assert "First point" in seen["text"]


def test_speakable_trims_long_text_on_a_word_boundary():
    out = V.speakable("word " * 1000)
    assert len(out) <= V.MAX_TTS_CHARS and not out.endswith("wor")


