"""Fish Audio Realtime (Realtime1-Mini) live engine: Fish's speech-to-speech model as the voice.

Fish Realtime is a full-duplex speech-to-speech agent over one WebSocket that speaks the OpenAI
Realtime API (GA event names) at ``wss://api.fish.audio/v1/realtime?model=realtime-1-mini``.
It answers conversation itself and hands real work to Hermes through the shared ``ask_hermes``
/ ``steer_hermes`` / ``cancel_hermes`` tools (``speech.voice.live_policy``).

Division of labour:

* this module resolves the Fish API credential, validates the voice/language settings and builds
  the ``session.update`` every surface sends after the handshake;
* the Desktop renderer (when its Fish Realtime transport is present) connects directly with a
  short-lived ephemeral token minted here; the Python client (``speech.voice.fish_live_client``)
  connects from the host with the profile's API key for the CLI and Discord voice channels.

Billing: ``realtime-1-mini`` costs $1.20 per session hour, billed per second from
``session.created`` until the socket closes, including silence.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import urllib.error
import urllib.request
from typing import Any, Optional

from hermes_cli.urllib_security import open_tls_or_loopback_url
from speech.voice.live_policy import MissingLiveCredential, openai_function_tools, realtime_instructions

logger = logging.getLogger(__name__)

MODEL = "realtime-1-mini"
DEFAULT_VOICE = "2321552f1b0d4120b89e59a108bfa9d7"  # Reese
DEFAULT_BASE_URL = "https://api.fish.audio"
INPUT_SAMPLE_RATE = 24_000
OUTPUT_SAMPLE_RATE = 24_000
WS_URL = f"wss://api.fish.audio/v1/realtime?model={MODEL}"
TOKEN_URL = f"{DEFAULT_BASE_URL}/v1/auth/tokens"
TOKEN_TTL_SECONDS = 120  # time to open the socket, independent of the call limit
SESSION_MAX_SECONDS = 1_800  # matches Fish Realtime's 30-minute session limit
LIVE_KEY = "FISH_REALTIME_API_KEY"
FALLBACK_KEY = "FISH_API_KEY"
_NO_CREDENTIAL_REASON = (
    "Add a Fish Audio API key (FISH_API_KEY or FISH_REALTIME_API_KEY) for the Realtime voice"
)
_VOICE_ID = re.compile(r"[0-9a-f]{32}")
_LANGUAGE = re.compile(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*")
_RESULT_DELIVERY = (
    "The task's result is spoken to the user automatically, word for word, as soon as it arrives; "
    "do not repeat or summarize it unless the user asks you to."
)


def _section(voice: dict[str, Any]) -> dict[str, Any]:
    section = voice.get("fish_live")
    return section if isinstance(section, dict) else {}


def _api_key(section: Optional[dict[str, Any]] = None) -> str:
    """The profile's Fish Realtime key: ``voice.fish_live.api_key``, else ``FISH_REALTIME_API_KEY``,
    else ``FISH_API_KEY`` (the key the Fish Audio TTS/STT plugin already uses; a classic key
    carries ``realtime:write`` and works for the server-side client, though only a scoped key with
    ``tokens:mint`` can mint the ephemeral tokens a browser/Desktop client needs)."""
    inline = str((section or {}).get("api_key") or "").strip()
    if inline:
        return inline
    for env_name in (LIVE_KEY, FALLBACK_KEY):
        try:
            from tools.tool_backend_helpers import resolve_provider_secret  # lazy: auth stack

            value = str(resolve_provider_secret(env_name, "fish-audio") or "").strip()
        except Exception:  # a readiness probe reports a broken credential store, never raises
            value = ""
        if not value:
            value = str(os.environ.get(env_name) or "").strip()
        if value:
            return value
    return ""


def _voice_id(section: dict[str, Any]) -> str:
    value = str(section.get("voice") or "").strip() or DEFAULT_VOICE
    return value if _VOICE_ID.fullmatch(value) else ""


def _language(section: dict[str, Any]) -> str:
    language = str(section.get("language") or "").strip() or "auto"
    if len(language) > 35 or not _LANGUAGE.fullmatch(language):
        raise ValueError("voice.fish_live.language must be auto or a BCP-47 language tag of at most 35 characters")
    return language


def fish_live_status(voice: dict[str, Any]) -> dict[str, Any]:
    """Non-secret readiness of the Fish Realtime engine for this profile. Never returns the key."""
    section = _section(voice)
    configured = bool(_api_key(section))
    return {
        "available": configured,
        "reason": None if configured else _NO_CREDENTIAL_REASON,
        "source": "Fish Audio API key" if configured else None,
        "auth": "api_key",
        "credentials": {"subscription": False, "api_key": configured},
        "model": MODEL,
        "voice": _voice_id(section),
    }


def fish_instructions(section: dict[str, Any], history: Optional[list[Any]] = None) -> str:
    return realtime_instructions(section, _RESULT_DELIVERY, history)


def _session(section: dict[str, Any], history: Optional[list[Any]] = None,
             *, input_rate: int = INPUT_SAMPLE_RATE) -> dict[str, Any]:
    voice_id = _voice_id(section)
    if not voice_id:
        raise ValueError("voice.fish_live.voice must be a 32-character lowercase hexadecimal Fish voice ID or blank")
    language = _language(section)
    return {
        "type": "realtime",
        "instructions": fish_instructions(section, history),
        "output_modalities": ["audio"],
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": input_rate},
                "transcription": {},  # enable caller transcripts, let Fish detect the input language
                "turn_detection": {"type": "semantic_vad", "eagerness": "low"},
            },
            "output": {"format": {"type": "audio/pcm", "rate": OUTPUT_SAMPLE_RATE}, "voice": voice_id},
        },
        "fish": {"language": language, "thinking": True, "include_reasoning": False},
        "tools": openai_function_tools(),
    }


def build_session_update(section: dict[str, Any], history: Optional[list[Any]] = None,
                         *, input_rate: int = INPUT_SAMPLE_RATE) -> dict[str, Any]:
    """The ``session.update`` sent right after the socket opens."""
    return {"type": "session.update", "session": _session(section, history, input_rate=input_rate)}


def direct_connection(voice: dict[str, Any], history: Optional[list[Any]] = None,
                      *, input_rate: int = INPUT_SAMPLE_RATE) -> dict[str, Any]:
    """The connection info the server-side Python client uses (CLI, Discord voice channels).

    Connects with the profile's API key directly (requires the ``realtime:write`` scope, which a
    classic key carries); raises ``MissingLiveCredential`` when the profile has no key.
    """
    key = _api_key(_section(voice))
    if not key:
        raise MissingLiveCredential(_NO_CREDENTIAL_REASON)
    session = _session(_section(voice), history, input_rate=input_rate)
    return {
        "token": key,
        "url": WS_URL,
        "model": MODEL,
        "voice": session["audio"]["output"]["voice"],
        "session_update": {"type": "session.update", "session": session},
    }


def _mint_token(key: str) -> str:
    """Mint a short-lived single-use realtime token (needs a scoped key with ``tokens:mint``)."""
    request = urllib.request.Request(
        TOKEN_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        data=json.dumps({
            "scopes": ["realtime:write"],
            "single_use": True,
            "ttl_seconds": TOKEN_TTL_SECONDS,
            "max_session_duration_seconds": SESSION_MAX_SECONDS,
        }).encode(),
        method="POST",
    )
    try:
        with open_tls_or_loopback_url(request, timeout=15) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read(1024).decode("utf-8", "replace")
        except Exception:
            pass
        exc.close()
        if exc.code == 401:
            raise RuntimeError("Fish Audio rejected the API key (401)") from None
        if exc.code == 403:
            code = (exc.headers or {}).get("x-fish-error-code", "") + " " + body
            if "classic_key_cannot_mint" in code.lower():
                raise RuntimeError("Fish Audio Realtime Desktop calls need a scoped API key with "
                                   "'tokens:mint' (set FISH_REALTIME_API_KEY)") from None
            raise RuntimeError("Fish Audio refused to mint a Realtime token (403)") from None
        raise RuntimeError(f"Fish Audio refused the Realtime session ({exc.code})") from None
    except (OSError, http.client.HTTPException):
        raise RuntimeError("Could not reach Fish Audio to start Realtime") from None
    except ValueError:
        raise RuntimeError("Fish Audio returned an invalid Realtime token response") from None
    token = payload.get("token") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token.startswith("ek-fish-") or token == key:
        raise RuntimeError("Fish Audio returned no usable Realtime token")
    return token


def create_fish_session(voice: dict[str, Any], history: Optional[list[Any]] = None) -> dict[str, Any]:
    """Mint a short-lived realtime token and return ``{token, url, model, voice, session_update}``.

    This is the Desktop/HTTP session shape; the Python client uses :func:`direct_connection`.
    Raises ``MissingLiveCredential`` without a key and ``RuntimeError`` when Fish refuses.
    """
    key = _api_key(_section(voice))
    if not key:
        raise MissingLiveCredential(_NO_CREDENTIAL_REASON)
    session = _session(_section(voice), history)
    return {
        "token": _mint_token(key),
        "url": WS_URL,
        "model": MODEL,
        "voice": session["audio"]["output"]["voice"],
        "session_update": {"type": "session.update", "session": session},
    }


__all__ = [
    "DEFAULT_VOICE",
    "FALLBACK_KEY",
    "LIVE_KEY",
    "MODEL",
    "OUTPUT_SAMPLE_RATE",
    "INPUT_SAMPLE_RATE",
    "WS_URL",
    "build_session_update",
    "create_fish_session",
    "direct_connection",
    "fish_live_status",
    "fish_instructions",
]
