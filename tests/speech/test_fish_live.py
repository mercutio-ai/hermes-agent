"""Fish Audio Realtime's token exchange, session update and direct Python connection.
No requests leave the test process."""

import io
import json
import urllib.error
import urllib.request

import pytest

from hermes_cli.config import OPTIONAL_ENV_VARS
from speech.voice import fish_live
from speech.voice.live_auth import KeyRejected
from speech.voice.live_policy import LIVE_PERSONA, MissingLiveCredential

_KEY = "synthetic-fish-key"


@pytest.fixture
def mint(monkeypatch):
    requests = []

    def capture(request, *, timeout):
        requests.append(request)
        return io.BytesIO(b'{"token":"ek-fish-test"}')

    monkeypatch.setenv("FISH_REALTIME_API_KEY", _KEY)
    monkeypatch.setattr(fish_live, "open_tls_or_loopback_url", capture)
    return requests


def test_only_the_ephemeral_token_reaches_the_renderer_and_only_the_socket_gets_history(mint):
    answer = fish_live.create_fish_session({}, [{"role": "user", "text": "private history"}])
    request, = mint
    assert request.full_url == "https://api.fish.audio/v1/auth/tokens"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == f"Bearer {_KEY}"
    assert json.loads(request.data) == {
        "scopes": ["realtime:write"], "single_use": True, "ttl_seconds": 120, "max_session_duration_seconds": 1800,
    }
    assert _KEY not in json.dumps(answer)
    assert answer["token"] == "ek-fish-test"
    assert answer["url"] == "wss://api.fish.audio/v1/realtime?model=realtime-1-mini"
    assert answer["session_update"]["type"] == "session.update"
    session = answer["session_update"]["session"]
    assert "private history" in session["instructions"]
    assert "model" not in session
    assert session["fish"] == {"language": "auto", "thinking": True, "include_reasoning": False}
    audio = session["audio"]
    assert audio["input"]["format"] == audio["output"]["format"] == {"type": "audio/pcm", "rate": 24_000}
    assert audio["input"]["transcription"] == {}
    assert audio["input"]["turn_detection"] == {"type": "semantic_vad", "eagerness": "low"}
    assert audio["output"]["voice"] == fish_live.DEFAULT_VOICE


def test_plugin_key_alone_cannot_enable_or_start_realtime(mint, monkeypatch):
    monkeypatch.delenv("FISH_REALTIME_API_KEY")
    monkeypatch.setenv("FISH_API_KEY", "plugin-key")
    assert OPTIONAL_ENV_VARS["FISH_REALTIME_API_KEY"]["password"] is True
    assert not fish_live.fish_live_status({})["available"]
    with pytest.raises(MissingLiveCredential, match="Settings → Voice"):
        fish_live.create_fish_session({})
    assert not mint


@pytest.mark.parametrize("field, value", [("voice", "alloy"), ("voice", "A" * 32), ("language", "en_US"),
                                           ("language", "en" + "-abc" * 9)])
def test_invalid_explicit_settings_fail_before_minting(mint, field, value):
    with pytest.raises(ValueError, match=rf"voice\.fish_live\.{field}"):
        fish_live.create_fish_session({"fish_live": {field: value}})
    assert not mint


@pytest.mark.parametrize("header, reason", [
    ("classic_key_cannot_mint", ""),
    ("", "classic_key_cannot_mint"),
    ("", "ephemeral_token_cannot_mint"),
    ("", "insufficient_scope"),
])
def test_rejected_key_points_to_realtime_setup(monkeypatch, header, reason):
    def refuse(request, *, timeout):
        body = json.dumps({"reason": reason, "message": f"Refused {_KEY}"}).encode()
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden",
                                     {"x-fish-error-code": header}, io.BytesIO(body))

    monkeypatch.setenv("FISH_REALTIME_API_KEY", _KEY)
    monkeypatch.setattr(fish_live, "open_tls_or_loopback_url", refuse)
    with pytest.raises(KeyRejected) as err:
        fish_live.create_fish_session({})
    assert err.value.key == "FISH_REALTIME_API_KEY"
    assert _KEY not in str(err.value)
    assert "Settings → Voice" in str(err.value)
    if "classic" in (header or reason):
        assert "cannot create temporary tokens for calls" in str(err.value)


@pytest.mark.parametrize("raw", [b"not JSON", b"{}", json.dumps({"token": _KEY}).encode()])
def test_bad_mint_never_hands_an_api_key_to_the_renderer(mint, monkeypatch, raw):
    monkeypatch.setattr(fish_live, "open_tls_or_loopback_url", lambda *a, **kw: io.BytesIO(raw))
    with pytest.raises(RuntimeError) as err:
        fish_live.create_fish_session({})
    assert _KEY not in str(err.value)


@pytest.mark.parametrize("kind, scopes, expected, missing", [
    ("classic", ["realtime:write"], "classic", []),
    ("scoped", ["agents:session"], "permissions", ["tokens:mint", "realtime:write"]),
    ("scoped", ["tokens:mint"], "permissions", ["realtime:write"]),
    ("scoped", ["realtime:write"], "permissions", ["tokens:mint"]),
    ("scoped", ["tokens:mint", "realtime:write"], "ready", []),
    ("scoped", "tokens:mint realtime:write", "unavailable", []),
    ("scoped", None, "unavailable", []),
    ("other", ["tokens:mint", "realtime:write"], "unavailable", []),
])
def test_check_uses_only_effective_grants(monkeypatch, kind, scopes, expected, missing):
    def inspect(self, request, *, timeout):
        return io.BytesIO(json.dumps({
            "key_type": kind, "effective_scopes": scopes, "scopes": ["tokens:mint", "realtime:write"],
            "name": _KEY,
        }).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", inspect)
    result = fish_live.check_fish_access(key=_KEY)
    assert result == {"status": expected, "missing": missing}


@pytest.mark.parametrize("error, expected", [
    (401, "invalid"), (302, "unavailable"), (429, "unavailable"), (503, "unavailable"),
    ("timeout", "unavailable"), ("malformed", "unavailable"),
])
def test_access_check_fails_closed_without_returning_provider_errors(monkeypatch, error, expected):
    def inspect(self, request, *, timeout):
        if error == "timeout":
            raise TimeoutError(_KEY)
        if error == "malformed":
            return io.BytesIO(_KEY.encode())
        raise urllib.error.HTTPError(request.full_url, error, _KEY, {}, io.BytesIO(_KEY.encode()))

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", inspect)
    assert fish_live.check_fish_access(key=_KEY) == {"status": expected, "missing": []}


@pytest.mark.parametrize("details", [
    {"required_scope": "realtime:write"},
    {"required_scopes": ["tokens:mint", "realtime:write"], "missing_scopes": ["realtime:write", _KEY]},
])
def test_mint_refusal_names_only_known_missing_permissions(mint, monkeypatch, details):
    def refuse(request, *, timeout):
        body = json.dumps({"code": "api_key_scope_forbidden", **details}).encode()
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(body))

    monkeypatch.setattr(fish_live, "open_tls_or_loopback_url", refuse)
    with pytest.raises(KeyRejected) as err:
        fish_live.create_fish_session({})
    assert "realtime:write" in str(err.value)
    assert "tokens:mint" not in str(err.value)
    assert _KEY not in str(err.value)


# --- direct Python client (CLI / Discord voice channels) -------------------------------------


def test_direct_credential_order_is_inline_then_realtime_key_then_fish_key(monkeypatch):
    monkeypatch.delenv("FISH_REALTIME_API_KEY", raising=False)
    monkeypatch.delenv("FISH_API_KEY", raising=False)

    class _SecretStore:
        values: dict[str, str] = {}

        @staticmethod
        def resolve_provider_secret(name, provider):
            assert provider == "fish-audio"
            return _SecretStore.values.get(name, "")

    from tools import tool_backend_helpers

    monkeypatch.setattr(tool_backend_helpers, "resolve_provider_secret",
                        _SecretStore.resolve_provider_secret)
    # Mint/Desktop path: the Realtime key (or an inline override) only.
    assert fish_live._api_key({}) == ""
    _SecretStore.values["FISH_API_KEY"] = "classic-key"
    assert fish_live._api_key({}) == ""
    # Direct Python path falls back to the plugin's classic key.
    assert fish_live._direct_key({}) == "classic-key"
    _SecretStore.values["FISH_REALTIME_API_KEY"] = "scoped-key"
    assert fish_live._api_key({}) == "scoped-key"
    assert fish_live._direct_key({}) == "scoped-key"
    assert fish_live._api_key({"api_key": "inline-key"}) == "inline-key"
    assert fish_live._direct_key({"api_key": "inline-key"}) == "inline-key"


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
    monkeypatch.setattr(fish_live, "_resolve_secret", lambda name: "")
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
    with pytest.raises(KeyRejected, match="cannot create temporary tokens"):
        fish_live.create_fish_session({})
