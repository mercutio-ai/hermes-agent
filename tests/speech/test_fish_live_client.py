"""The Fish Realtime Python client (``speech.voice.fish_live_client``) against a local stand-in
of Fish's realtime socket: Bearer auth, exact-speech responses, tool outputs and ignored hand-offs.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from tests.waiting import wait_until

pytest.importorskip("websockets.sync.server")
from websockets.sync.server import serve

from speech.voice.fish_live_client import FishVoiceSession, load_surface_config

SESSION_UPDATE = {
    "type": "session.update",
    "session": {
        "type": "realtime",
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}},
        "fish": {"language": "es"},
    },
}


class _Mic:
    def __init__(self, on_frame):
        self.on_frame = on_frame

    def close(self):
        pass


class _Sink:
    def __init__(self):
        self.written: list[bytes] = []
        self.cleared = 0

    def write(self, chunk):
        self.written.append(chunk)

    def clear(self):
        self.cleared += 1

    def close(self):
        pass


class _StandIn:
    def __init__(self):
        self.received: list[dict] = []
        self.auth_headers: list[str] = []
        self.connected = threading.Event()
        self._ws = None
        self._server = serve(self._handle, "127.0.0.1", 0)
        self.url = f"ws://127.0.0.1:{self._server.socket.getsockname()[1]}/v1/realtime"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def _handle(self, ws):
        self._ws = ws
        self.auth_headers.append(ws.request.headers.get("Authorization", ""))
        self.connected.set()
        for raw in ws:
            self.received.append(json.loads(raw))

    def push(self, event):
        assert self._ws is not None
        self._ws.send(json.dumps(event))

    def wait_for(self, predicate, timeout=5.0):
        return wait_until(lambda: [e for e in self.received if predicate(e)], timeout=timeout,
                          what=f"a matching client event; got {[e.get('type') for e in self.received]}")

    def close(self):
        self._server.shutdown()


@pytest.fixture
def standin():
    server = _StandIn()
    yield server
    server.close()


def _mint(standin, token="fish-key-123"):
    def mint(voice, history):
        return {"url": standin.url, "token": token, "session_update": SESSION_UPDATE}
    return mint


def _session(mint, *, on_transcript=lambda text, utterance: None, on_state=None, on_function_call=None,
             greeting=False, sink_factory=_Sink):
    return FishVoiceSession(
        load_surface_config({"greeting": greeting}),
        mint_fn=mint,
        on_transcript=on_transcript,
        on_state=on_state,
        on_function_call=on_function_call,
        mic_factory=_Mic,
        playout_sink_factory=sink_factory,
        require_local_audio=False,
    )


def _response_create(event):
    return event.get("type") == "response.create"


def _instructions(event):
    return str(event.get("response", {}).get("instructions", ""))


def test_connects_with_bearer_key_and_sends_the_fish_session_update(standin):
    session = _session(_mint(standin))
    session.start()
    session.set_armed(True)
    try:
        assert standin.connected.wait(5)
        assert standin.auth_headers == ["Bearer fish-key-123"]
        first = standin.wait_for(lambda e: True)[0]
        assert first == SESSION_UPDATE
    finally:
        session.stop()


def test_greeting_is_sent_as_a_response_create_with_the_exact_line(standin):
    session = _session(_mint(standin), greeting=True)
    session.start()
    session.set_armed(True)
    try:
        standin.wait_for(lambda e: e.get("type") == "session.update")
        standin.push({"type": "session.updated", "session": SESSION_UPDATE["session"]})
        create = standin.wait_for(_response_create)[0]
        assert _instructions(create) == (
            "Say this to the user now, word for word, exactly as written, with nothing added, omitted "
            "or paraphrased before or after it: Hey, what can I do?")
    finally:
        session.stop()


def test_function_call_is_dispatched_and_its_output_continues_without_response_create(standin):
    calls: list[tuple] = []
    session = _session(_mint(standin), on_function_call=lambda name, call_id, args: calls.append((name, call_id, args)))
    session.start()
    session.set_armed(True)
    try:
        standin.wait_for(lambda e: e.get("type") == "session.update")
        standin.push({"type": "session.updated", "session": SESSION_UPDATE["session"]})
        standin.push({"type": "response.created", "response": {"id": "resp_tool"}})
        call = {"type": "function_call", "call_id": "c1", "name": "ask_hermes",
                "arguments": json.dumps({"request": "what time is it"}), "status": "completed"}
        standin.push({"type": "response.function_call_arguments.done", "response_id": "resp_tool",
                      "call_id": "c1", "name": "ask_hermes", "arguments": call["arguments"]})
        standin.push({"type": "response.output_item.done", "response_id": "resp_tool", "item": call})
        standin.push({"type": "response.done", "response": {"id": "resp_tool", "status": "completed", "output": [call]}})
        wait_until(lambda: calls, what="the hand-off tool callback")
        assert calls == [("ask_hermes", "c1", call["arguments"])]

        session.send_function_output("c1", {"status": "working"})
        output = standin.wait_for(lambda e: e.get("item", {}).get("type") == "function_call_output")[0]
        assert output["item"] == {"type": "function_call_output", "call_id": "c1",
                                  "output": json.dumps({"status": "working"})}
        time.sleep(0.3)
        assert not [e for e in standin.received if _response_create(e)]  # Fish continues by itself

        # Forced speech waits for the automatic continuation instead of jumping ahead of it.
        session.speak_verbatim("Done.")
        time.sleep(0.3)
        assert not [e for e in standin.received if _response_create(e)]
        standin.push({"type": "response.created", "response": {"id": "resp_cont"}})
        standin.push({"type": "response.done", "response": {"id": "resp_cont", "status": "completed", "output": []}})
        create = standin.wait_for(_response_create)[0]
        assert _instructions(create).endswith("Done.")
    finally:
        session.stop()


def test_ignored_hand_off_cancels_the_continuation_response(standin):
    session = _session(_mint(standin))
    session.start()
    session.set_armed(True)
    try:
        standin.wait_for(lambda e: e.get("type") == "session.update")
        session.send_function_output("c9", {"status": "ignored"}, respond=False)
        standin.wait_for(lambda e: e.get("item", {}).get("type") == "function_call_output")
        standin.push({"type": "response.created", "response": {"id": "resp_ignored"}})
        standin.push({"type": "response.output_audio.delta", "response_id": "resp_ignored",
                      "item_id": "i1", "content_index": 0, "delta": "AAAA"})
        cancel = standin.wait_for(lambda e: e.get("type") == "response.cancel")[0]
        assert cancel == {"type": "response.cancel"}
    finally:
        session.stop()


def test_speech_started_drops_queued_audio_without_a_truncate_event(standin):
    session = _session(_mint(standin))
    session.start()
    session.set_armed(True)
    try:
        standin.wait_for(lambda e: e.get("type") == "session.update")
        standin.push({"type": "response.created", "response": {"id": "r1"}})
        standin.push({"type": "response.output_audio.delta", "response_id": "r1", "item_id": "i1",
                      "content_index": 0, "delta": "AAAA"})
        standin.push({"type": "input_audio_buffer.speech_started", "item_id": "u1"})
        time.sleep(0.3)
        assert not [e for e in standin.received if e.get("type") == "conversation.item.truncate"]
    finally:
        session.stop()


def test_transcript_event_reaches_the_surface_with_the_utterance_item_id(standin):
    heard: list[tuple[str, str]] = []
    session = _session(_mint(standin), on_transcript=lambda text, item: heard.append((text, item)))
    session.start()
    session.set_armed(True)
    try:
        standin.wait_for(lambda e: e.get("type") == "session.update")
        standin.push({"type": "conversation.item.input_audio_transcription.completed",
                      "item_id": "item_user_1", "content_index": 0, "transcript": "Hola Mercury"})
        wait_until(lambda: heard, what="the transcript callback")
        assert heard == [("Hola Mercury", "item_user_1")]
    finally:
        session.stop()
