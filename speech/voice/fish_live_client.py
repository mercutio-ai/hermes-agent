"""Fish Audio Realtime for the CLI and Discord voice channels: the Python client.

Surfaces that own their audio in Python (``/voice on`` in the interactive CLI, a Discord voice
channel) run Fish's Realtime1-Mini (``realtime-1-mini``) over the same profile credential the
Fish Audio plugin uses. This module reuses the transport/session machinery of the Grok Voice
Python client (``speech.voice.grok_live_client``: threads, mic gating, playout, heard ledger,
tool-call settlement) and overrides only the wire differences Fish Realtime defines:

* connects straight to ``wss://api.fish.audio/v1/realtime?model=realtime-1-mini`` with
  ``Authorization: Bearer <key>`` (a classic key carries ``realtime:write``; no ephemeral mint);
* has no ``force_message``: exact speech is a ``response.create`` with per-response
  ``instructions`` (the model reads the text word for word);
* after a ``conversation.item.create`` ``function_call_output`` the agent continues by itself,
  so no ``response.create`` is sent (and an ignored hand-off must cancel its continuation);
* ignores ``conversation.item.truncate`` (the server cuts interrupted turns itself);
* audio deltas arrive at playback pace, so the caller's silence frames keep the session clock
  advancing (the inherited frame pump already sends them).
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from typing import Any, Optional

from hermes_cli.version_info import hermes_user_agent
from speech.voice import fish_live
from speech.voice.grok_live_client import (
    INPUT_SAMPLE_RATE,
    GrokVoiceError,
    GrokVoiceRejected,
    GrokVoiceSession,
    GrokVoiceSurfaceConfig,
    _is_permanent,
    _refusal_status,
    _response_of,
    load_surface_config as _load_surface_config,
)
from speech.voice.live_policy import MissingLiveCredential

logger = logging.getLogger(__name__)

# How long a tool-output continuation may take to start before forced speech is let through.
_CONTINUATION_WAIT_S = 5.0
_SAY_EXACTLY = (
    "Say this to the user now, word for word, exactly as written, with nothing added, omitted or "
    "paraphrased before or after it: "
)


class FishVoiceError(GrokVoiceError):
    """The Fish Realtime session cannot be started."""


class FishVoiceRejected(GrokVoiceRejected, FishVoiceError):
    """Fish refused the session (bad key, missing scope, no credit): retrying cannot help."""


def load_surface_config(voice_cfg: Any) -> GrokVoiceSurfaceConfig:
    """The Fish Realtime surface settings from the profile's ``voice.fish_live`` block."""
    return _load_surface_config(voice_cfg, section_name="fish_live")


def cli_fish_voice_selected(voice_cfg: Any) -> bool:
    """True when ``/voice on`` should run Fish Realtime: ``voice.voice_chat_mode: fish-live``."""
    from speech.voice.live_engines import normalize_voice_chat_mode

    voice = voice_cfg if isinstance(voice_cfg, dict) else {}
    return normalize_voice_chat_mode(voice.get("voice_chat_mode")) == "fish-live"


def check_requirements(voice_cfg: Any, *, require_local_audio: bool = True,
                       check_credential: bool = True) -> tuple[bool, str]:
    """``(ok, detail)``: the packages (and, unless ``check_credential`` is off, the Fish key)
    Fish Realtime needs. Never raises."""
    try:
        import websockets.sync.client  # noqa: F401 — optional voice extra
        if require_local_audio:
            import numpy  # noqa: F401
            from tools.tts_tool import _import_sounddevice

            _import_sounddevice()
    except ImportError:
        return False, "websockets/sounddevice/numpy not installed (pip install 'hermes-agent[voice]')"
    except OSError as exc:  # PortAudio missing, or installed with no reachable audio backend
        return False, f"no local audio: {exc}"
    if not check_credential:
        return True, ""
    # The Python client connects with the profile's API key directly (a classic FISH_API_KEY
    # carries realtime:write), so the Desktop-oriented status (mint key only) is not used here.
    voice = voice_cfg if isinstance(voice_cfg, dict) else {}
    try:
        fish_live.direct_connection(voice)
    except MissingLiveCredential as exc:
        return False, str(exc)
    except ValueError as exc:
        return False, str(exc)
    except Exception as exc:  # a readiness probe reports a broken credential store, never raises
        logger.debug("Fish Realtime readiness check failed", exc_info=True)
        return False, f"Fish Audio credential check failed: {exc}"
    return True, ""


def _default_connect(url: str, token: str) -> Any:
    """Open the Fish Realtime socket with the profile's API key (server-side, no ephemeral token)."""
    from websockets.exceptions import InvalidStatus  # lazy: optional voice extra
    from websockets.sync.client import connect

    try:
        return connect(url, additional_headers={"Authorization": f"Bearer {token}",
                                                "User-Agent": hermes_user_agent("Hermes-Agent")},
                       open_timeout=10, max_size=2**22)
    except InvalidStatus as exc:
        status = exc.response.status_code
        if not _is_permanent(status):
            raise
        body = bytes(exc.response.body or b"").decode("utf-8", "replace")[:300]
        raise FishVoiceRejected(f"Fish Audio rejected the realtime connection (HTTP {status}): {body}") from exc


def _direct_grant(voice: dict[str, Any], history: Optional[list[Any]]) -> dict[str, Any]:
    """The connection info for the Python client: direct API-key connect, 16 kHz input audio."""
    try:
        return fish_live.direct_connection(voice, history, input_rate=INPUT_SAMPLE_RATE)
    except MissingLiveCredential as exc:
        raise FishVoiceRejected(str(exc)) from exc
    except ValueError as exc:
        raise FishVoiceRejected(str(exc)) from exc


class FishVoiceSession(GrokVoiceSession):
    """One Fish Realtime call: microphone → socket → model turn-taking, the voice's speech → speaker.

    Public surface and callbacks are identical to :class:`GrokVoiceSession`, so the CLI and the
    Discord call owner drive both engines through the same interface.
    """

    def __init__(self, cfg: GrokVoiceSurfaceConfig, **kwargs: Any):
        kwargs["connect_fn"] = kwargs.get("connect_fn") or _default_connect
        kwargs["mint_fn"] = kwargs.get("mint_fn") or _direct_grant
        super().__init__(cfg, **kwargs)
        # Fish continues a turn by itself after a tool result; hold our own responses until its
        # continuation starts (or the wait expires) so queued forced speech cannot interleave.
        self._awaiting_continuation = False
        self._continuation_timer: Optional[threading.Timer] = None
        # Ignored hand-offs: the server still starts a continuation response; cancel it.
        self._suppress_responses = 0
        self._suppressed_responses: set[str] = set()

    # -- lifecycle ----------------------------------------------------------

    def stop(self) -> None:
        with self._speech_lock:
            self._cancel_continuation_locked()
        super().stop()

    def _cancel_continuation_locked(self) -> None:
        timer = self._continuation_timer
        if timer is not None:
            timer.cancel()
            self._continuation_timer = None
        self._awaiting_continuation = False

    def _continuation_expired(self) -> None:
        with self._speech_lock:
            if not self._awaiting_continuation:
                return
            self._awaiting_continuation = False
        self._pump()

    def _open_session(self) -> Any:
        with self._speech_lock:
            self._cancel_continuation_locked()
            self._suppress_responses = 0
            self._suppressed_responses.clear()
        return super()._open_session()

    # -- response slot / forced speech --------------------------------------

    def _can_start_turn_locked(self) -> bool:
        return not self._awaiting_continuation and super()._can_start_turn_locked()

    def _pump(self) -> None:
        """Start what waited: queued exact speech first, then a deferred ``response.create``.

        Fast path: while the previous response is still running, return without sending.
        """
        with self._speech_lock:
            if not self._can_start_turn_locked():
                return
            text = self._speech_queue.popleft() if self._speech_queue else None
            create = text is None and self._pending_response
            if text is None and not create:
                return
            self._pending_response = False
            self._reserve_slot_locked()
        if text is not None:
            sent = self._send_event({
                "type": "response.create",
                "response": {"instructions": _SAY_EXACTLY + text},
            })
        else:
            sent = self._send_event({"type": "response.create"})
        if not sent:  # a socket that just dropped: the turn waits for the next connection
            with self._speech_lock:
                if text is not None:
                    self._speech_queue.appendleft(text)
                else:
                    self._pending_response = True
                self._release_slot_locked()

    def send_function_output(self, call_id: str, output: Any, *, respond: bool = True) -> None:
        """Complete a tool call. Fish continues the turn by itself once the result arrives, so
        ``respond=True`` only sends the output and holds the response slot until that
        continuation starts; ``respond=False`` sends the output and cancels the continuation."""
        payload = output if isinstance(output, str) else json.dumps(output)
        if not respond:
            with self._speech_lock:
                self._suppress_responses += 1
        self._send_event({
            "type": "conversation.item.create",
            "item": {"type": "function_call_output", "call_id": call_id, "output": payload},
        })
        if respond:
            with self._speech_lock:
                self._cancel_continuation_locked()
                self._awaiting_continuation = True
                timer = threading.Timer(_CONTINUATION_WAIT_S, self._continuation_expired)
                timer.daemon = True
                self._continuation_timer = timer
                timer.start()

    def cancel_response(self) -> None:
        """Stop the voice's speech in flight (wake-name miss, barge-in)."""
        self.clear_playout()
        with self._speech_lock:
            self._speech_queue.clear()
            self._pending_response = False
            active = self._slot != "free"
        if active:
            self._send_event({"type": "response.cancel"})

    def clear_playout(self) -> None:
        """Drop queued speech audio (barge-in, pause). Fish cuts interrupted turns in its own
        history from its playback schedule, so no ``conversation.item.truncate`` is sent."""
        now = time.monotonic()
        self._heard.cut(now)
        try:
            while True:
                self._playout_q.get_nowait()
        except queue.Empty:
            pass
        clear = getattr(self._playout_sink, "clear", None)  # buffering sinks hold written audio too
        if clear is not None:
            try:
                clear()
            except Exception:
                logger.debug("Fish Realtime playout sink clear failed", exc_info=True)

    # -- server events ------------------------------------------------------

    def _evt_response_created(self, event: dict[str, Any]) -> None:
        response = _response_of(event)
        rid = str(response.get("id") or "")
        with self._speech_lock:
            self._cancel_continuation_locked()
            suppressed = self._suppress_responses > 0
            if suppressed:
                self._suppress_responses -= 1
                if rid:
                    self._suppressed_responses.add(rid)
        super()._evt_response_created(event)
        if suppressed:
            self.clear_playout()
            self._send_event({"type": "response.cancel"})

    def _evt_response_done(self, event: dict[str, Any]) -> None:
        rid = str(_response_of(event).get("id") or "")
        if rid:
            self._suppressed_responses.discard(rid)
        super()._evt_response_done(event)

    def _evt_audio_delta(self, event: dict[str, Any]) -> None:
        if str(event.get("response_id") or "") in self._suppressed_responses:
            return
        super()._evt_audio_delta(event)

    # The base client dispatches through a map of unbound base-class methods, so the overrides
    # above must be re-bound here or the base handlers would run instead.
    _EVENT_HANDLERS = {  # ty: ignore[invalid-assignment]
        **GrokVoiceSession._EVENT_HANDLERS,
        "response.created": _evt_response_created,
        "response.done": _evt_response_done,
        "response.output_audio.delta": _evt_audio_delta,
        "response.audio.delta": _evt_audio_delta,
    }


__all__ = [
    "FishVoiceError",
    "FishVoiceRejected",
    "FishVoiceSession",
    "check_requirements",
    "cli_fish_voice_selected",
    "load_surface_config",
]
