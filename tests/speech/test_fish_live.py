"""Fish Audio Realtime (Realtime1-Mini) engine module: credential resolution, session update shape."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from speech.voice import fish_live
from speech.voice.live_policy import LIVE_PERSONA, MissingLiveCredential


def _status(monkeypatch, voice):
    return fish_live.fish_live_status(voice)


def test_voice_fallback_order_is_inline_then_realtime_key_then_fish_key(monkeypatch):
    monkeypatch.delenv("FISH_REALTIME_API_KEY", raising=False)
    monkeypatch.delenv("FISH_API_KEY", raising=False)
    resolved: dict[str, str] = {}

    def resolve(name, provider):
        assert provider == "fish-audio"
        return resolved.get(name, "")

    from tools import tool_backend_helpers

    monkeypatch.setattr(tool_backend_helpers, "resolve_provider_secret", resolve)
    assert fish_live._api_key({}) == ""
    resolved["FISH_API_KEY"] = "classic-key"
    assert fish_live._api_key({}) == "classic-key"
    resolved["FISH_REALTIME_API_KEY"] = "scoped-key"
    assert fish_live._api_key({}) == "scoped-key"
    assert fish_live._api_key({"api_key": "inline-key"}) == "inline-key"


def test_status_reports_readiness_without_leaking_the_key(monkeypatch):
    monkeypatch.setattr(fish_live, "_api_key", lambda section=None: "")
    missing = fish_live.fish_live_status({"fish_live": {"voice": ""}})
    assert missing["available"] is False and missing["reason"]
    assert missing["model"] == "realtime-1-mini"
    assert missing["voice"] == fish_live.DEFAULT_VOICE

    monkeypatch.setattr(fish_live, "_api_key", lambda section=None: "fish-secret-key")
    ready = fish_live.fish_live_status({"fish_live": {"voice": "f40c5dc43e7e4e3ba641b6e8b53ad7c2"}})
    assert ready["available"] is True and ready["reason"] is None
    assert ready["voice"] == "f40c5dc43e7e4e3ba641b6e8b53ad7c2"
    assert "fish-secret-key" not in json.dumps(ready)


def test_direct_connection_builds_a_fish_realtime_session_update(monkeypatch):
    monkeypatch.setattr(fish_live, "_api_key", lambda section=None: "fish-secret-key")
    voice = {"fish_live": {"voice": "f40c5dc43e7e4e3ba641b6e8b53ad7c2", "language": "es",
                           "instructions": "Speak slowly."}}
    grant = fish_live.direct_connection(voice, [{"role": "user", "content": "hi"}], input_rate=16_000)

    assert grant["url"] == "wss://api.fish.audio/v1/realtime?model=realtime-1-mini"
    assert grant["token"] == "fish-secret-key"
    assert grant["model"] == "realtime-1-mini"
    update = grant["session_update"]
    assert update["type"] == "session.update"
    session = update["session"]
    assert session["type"] == "realtime"
    assert session["output_modalities"] == ["audio"]
    assert session["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 16_000}
    assert session["audio"]["input"]["transcription"] == {}
    assert session["audio"]["input"]["turn_detection"] == {"type": "semantic_vad", "eagerness": "low"}
    assert session["audio"]["output"] == {"format": {"type": "audio/pcm", "rate": 24_000},
                                          "voice": "f40c5dc43e7e4e3ba641b6e8b53ad7c2"}
    assert session["fish"]["language"] == "es"
    assert session["fish"]["thinking"] is True
    assert [tool["name"] for tool in session["tools"]] == ["ask_hermes", "steer_hermes", "cancel_hermes"]
    assert LIVE_PERSONA in session["instructions"]
    assert "Speak slowly." in session["instructions"]
    assert "Prior conversation context" in session["instructions"]


def test_blank_voice_uses_reese_and_bad_voice_or_language_is_rejected(monkeypatch):
    monkeypatch.setattr(fish_live, "_api_key", lambda section=None: "fish-secret-key")
    blank = fish_live.build_session_update({})
    assert blank["session"]["audio"]["output"]["voice"] == fish_live.DEFAULT_VOICE
    assert blank["session"]["fish"]["language"] == "auto"

    with pytest.raises(ValueError, match="32-character lowercase hexadecimal"):
        fish_live.build_session_update({"voice": "alloy"})
    with pytest.raises(ValueError, match="BCP-47"):
        fish_live.build_session_update({"language": "not a language"})


def test_direct_connection_needs_a_key(monkeypatch):
    monkeypatch.setattr(fish_live, "_api_key", lambda section=None: "")
    with pytest.raises(MissingLiveCredential):
        fish_live.direct_connection({})


def test_create_fish_session_mints_a_short_lived_realtime_token(monkeypatch):
    monkeypatch.setattr(fish_live, "_api_key", lambda section=None: "fish-secret-key")
    seen = {}

    class _Resp:
        def read(self, *_a):
            return json.dumps({"token": "ek-fish-abc"}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def mint(req, timeout=0):
        seen.update(url=req.full_url, headers=dict(req.header_items()), body=json.loads(req.data))
        return _Resp()

    monkeypatch.setattr(fish_live, "open_tls_or_loopback_url", mint)
    result = fish_live.create_fish_session({"fish_live": {}})

    assert result["token"] == "ek-fish-abc"
    assert result["url"] == fish_live.WS_URL
    assert result["session_update"]["session"]["audio"]["input"]["format"]["rate"] == 24_000
    assert seen["url"] == "https://api.fish.audio/v1/auth/tokens"
    assert seen["headers"]["Authorization"] == "Bearer fish-secret-key"
    assert seen["body"]["scopes"] == ["realtime:write"]
    assert seen["body"]["single_use"] is True
    assert seen["body"]["max_session_duration_seconds"] == fish_live.SESSION_MAX_SECONDS


def test_classic_key_mint_refusal_explains_the_scoped_key_requirement(monkeypatch):
    monkeypatch.setattr(fish_live, "_api_key", lambda section=None: "fish-classic")
    body = json.dumps({"code": "classic_key_cannot_mint", "message": "Classic API keys cannot mint"}).encode()

    def refuse(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 403, "forbidden", {}, io.BytesIO(body))

    monkeypatch.setattr(fish_live, "open_tls_or_loopback_url", refuse)
    with pytest.raises(RuntimeError, match="tokens:mint"):
        fish_live.create_fish_session({})
