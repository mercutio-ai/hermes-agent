"""Voice-channel live engine selection: ``voice.fish_live.discord`` and ``voice.grok_live.discord``."""

from __future__ import annotations

import asyncio

import pytest

from gateway.voice_realtime import calls as calls_mod
from gateway.voice_realtime.calls import GrokVoiceCalls, LiveVoiceCalls, VoiceChannelCallConfig, voice_channel_config

GUILD = 222


def test_fish_live_discord_config_selects_fish_and_forces_full_duplex():
    cfg = voice_channel_config({"fish_live": {"discord": True, "require_wake_name": "true",
                                              "wake_names": ["Mercury"], "discord_text_mirror": True}})
    assert isinstance(cfg, VoiceChannelCallConfig) and cfg.engine == "fish-live"
    assert cfg.surface.discord is True
    assert cfg.surface.full_duplex is True
    assert cfg.surface.idle_pause_seconds == 0.0
    assert cfg.surface.require_wake_name == "true"
    assert cfg.surface.wake_names == ("Mercury",)
    assert cfg.surface.discord_text_mirror is True


@pytest.mark.parametrize("voice", [{}, {"fish_live": {"discord": False}, "grok_live": {"discord": False}}])
def test_no_live_engine_enabled_leaves_the_classic_pipeline(voice):
    assert voice_channel_config(voice) is None


def test_grok_keeps_precedence_when_both_engines_are_enabled():
    cfg = voice_channel_config({"grok_live": {"discord": True}, "fish_live": {"discord": True}})
    assert cfg.engine == "grok-live"


class _Transport:
    def open_mic(self, guild_id, on_frame):
        return None

    def open_speaker(self, guild_id):
        return None

    def forget(self, guild_id):
        pass

    def speaker_id(self, guild_id):
        return 0

    def human_count(self, guild_id):
        return 1

    def bot_name(self):
        return "Hermes"

    def touch(self, guild_id):
        pass

    def utterance_started(self, guild_id):
        pass

    def utterance_speaker(self, guild_id):
        return 0


def test_start_instantiates_the_fish_session_class(monkeypatch):
    seen = {}

    class _FakeFishSession:
        alive = True
        config = None

        def __init__(self, cfg, **kwargs):
            seen["cfg"] = cfg
            seen["kwargs"] = kwargs
            self.config = cfg
            self.started = self.armed = False

        def start(self):
            self.started = True

        def set_armed(self, armed):
            self.armed = armed

        def stop(self):
            pass

    monkeypatch.setattr(calls_mod, "_ENGINES", tuple(
        (name, load, _FakeFishSession if name == "fish-live" else cls)
        for name, load, cls in calls_mod._ENGINES))
    cfg = voice_channel_config({"fish_live": {"discord": True}})
    calls = GrokVoiceCalls(_Transport(), lambda *args: None)
    assert isinstance(calls, LiveVoiceCalls)

    ok = asyncio.run(_start(calls, cfg))

    assert ok is True
    assert seen["cfg"] is cfg.surface
    assert {"on_transcript", "on_function_call", "mic_factory", "playout_sink_factory"} <= set(seen["kwargs"])
    session = calls.session(GUILD)
    assert isinstance(session, _FakeFishSession) and session.started and session.armed


async def _start(calls, cfg):
    return calls.start(GUILD, cfg)
