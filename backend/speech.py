"""Voice for the assistant: Gnani Vachana speech-to-text and text-to-speech, called from the server only.

Gnani allows one active request per key, so calls are serialised. Read-aloud is limited to text the assistant
itself produced in this session, so the endpoint cannot be used as a general speech service.

Latency: one keep-alive connection is reused, calls are spaced from request start (not end), synthesized audio
is cached, and a long reply is read in sentence batches so playback starts after only the first short one.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import time
from collections import OrderedDict

import httpx

from . import chat as C

BASE = "https://api.vachana.ai"
STT_URL = f"{BASE}/stt/v3"
TTS_URL = f"{BASE}/api/v1/tts/inference"
LANGS = {"en-IN", "hi-IN"}
MAX_AUDIO_BYTES = 2 * 1024 * 1024        # 30 s of 16 kHz mono WAV is about 1 MB
MAX_TTS_CHARS = 1800                     # the API allows 2048
MIN_GAP_S = 1.1                          # one request per second per key, counted from request start
FIRST_CHARS = 140                        # the first batch is short so audio starts quickly
NEXT_CHARS = 450                         # later batches are larger: fewer calls, played while they load
CACHE_MAX = 64
KEYTERMS = "K562,RPE1,CRISPRi,Perturb-seq,ALC-AUC,Spearman"

_gate = asyncio.Lock()
_last = 0.0
_transport: httpx.AsyncBaseTransport | None = None   # tests inject a mock here
_client_for: tuple | None = None                     # (loop, transport, client): reused so each call skips the TLS handshake
_cache: OrderedDict[tuple, bytes] = OrderedDict()    # synthesized audio by (model, voice, language, text)


def _client() -> httpx.AsyncClient:
    global _client_for
    loop = asyncio.get_running_loop()
    if _client_for is None or _client_for[0] is not loop or _client_for[1] is not _transport:
        _client_for = (loop, _transport, httpx.AsyncClient(timeout=40, transport=_transport))
    return _client_for[2]


def credentials() -> tuple[str, dict]:
    env = C._read_env()
    key = env.get("GNANI_API_KEY", "").strip()
    if not key:
        raise C.ChatError(503, "unavailable", "Voice is not configured on the server.")
    return key, env


def _message(r: httpx.Response) -> str:
    try:
        j = r.json()
    except ValueError:
        return ""
    if isinstance(j, dict):
        for part in (j.get("error"), j.get("detail"), j):
            if isinstance(part, dict) and isinstance(part.get("message"), str):
                return part["message"][:200]
    return ""


async def _post(url: str, key: str, **kwargs) -> httpx.Response:
    """One call at a time, at least MIN_GAP_S apart, with a single retry on a rate limit."""
    global _last
    async with _gate:
        client = _client()
        for attempt in range(2):
            wait = MIN_GAP_S - (time.monotonic() - _last)
            if wait > 0:
                await asyncio.sleep(wait)
            _last = time.monotonic()
            try:
                r = await client.post(url, headers={"X-API-Key-ID": key}, **kwargs)
            except httpx.HTTPError as err:
                raise C.ChatError(503, "unavailable", f"Voice is temporarily unavailable ({type(err).__name__}).") from err
            if r.status_code != 429 or attempt:
                break
    if r.status_code == 200:
        return r
    if r.status_code == 400:
        raise C.ChatError(400, "invalid", _message(r) or "The voice service rejected the request.")
    if r.status_code in (401, 403):
        raise C.ChatError(503, "unavailable", "Voice is not authorised on the server.")
    if r.status_code == 429:
        raise C.ChatError(503, "busy_model", "Voice is busy. Please try again in a moment.")
    raise C.ChatError(503, "unavailable", f"Voice is temporarily unavailable (status {r.status_code}).")


async def transcribe(wav: bytes, language: str) -> dict:
    if language not in LANGS:
        raise ValueError("language must be en-IN or hi-IN")
    if not wav or len(wav) > MAX_AUDIO_BYTES or wav[:4] != b"RIFF":
        raise ValueError("Send a WAV recording of up to 30 seconds")
    key, env = credentials()
    model = env.get("GNANI_STT_MODEL", "").strip()
    v3 = "v3" in model
    data = {"language_code": "hi-IN,en-IN" if (v3 and language == "hi-IN") else language}   # Hindi speakers mix in English terms
    if model:
        data["model"] = model
    if v3:
        data["keyterms"] = KEYTERMS
    r = await _post(STT_URL, key, files={"audio_file": ("question.wav", wav, "audio/wav")}, data=data)
    text = (r.json().get("transcript") or "").strip()
    return {"text": text}


_MD = re.compile(r"(\*\*|__|`|#+\s*|^\s*[-*•]\s+)", re.M)


def speakable(text: str) -> str:
    """Plain sentences for the voice: no markdown marks, bullets read as separate sentences."""
    t = _MD.sub("", text).replace("\n", ". ")
    t = re.sub(r"\.\s*\.", ".", re.sub(r"\s+", " ", t)).strip()
    return t[:MAX_TTS_CHARS].rsplit(" ", 1)[0] if len(t) > MAX_TTS_CHARS else t


def split_parts(text: str) -> list[str]:
    """The speakable text in sentence batches: a short first one, then larger ones."""
    parts: list[str] = []
    cur = ""
    for sent in re.split(r"(?<=[.!?।])\s+", speakable(text)):
        if not sent:
            continue
        if cur and len(cur) + 1 + len(sent) > (FIRST_CHARS if not parts else NEXT_CHARS):
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    return parts or [""]


async def synthesize(s, text: str, language: str, part: int = 0) -> tuple[bytes, str]:
    if language not in LANGS:
        raise ValueError("language must be en-IN or hi-IN")
    if hashlib.sha256(text.encode()).hexdigest() not in s.chat.get("replies", []):
        raise ValueError("Only the assistant's own replies can be read aloud")
    key, env = credentials()
    model, voice = env.get("GNANI_TTS_MODEL", "").strip(), env.get("GNANI_TTS_VOICE", "").strip()
    if not model:
        raise C.ChatError(503, "unavailable", "Voice is not configured on the server.")
    parts = split_parts(text)
    if not 0 <= part < len(parts):
        raise ValueError("No such part of the reply")
    ck = (model, voice, language, parts[part])
    if ck in _cache:
        _cache.move_to_end(ck)
        return _cache[ck], "audio/mpeg"
    body = {"text": parts[part], "model": model, "language": language,
            "audio_config": {"sample_rate": 24000, "container": "mp3", "bitrate": "64k"}}
    if voice:
        body["voice"] = voice
    r = await _post(TTS_URL, key, json=body)
    _cache[ck] = r.content
    while len(_cache) > CACHE_MAX:
        _cache.popitem(last=False)
    return r.content, "audio/mpeg"
