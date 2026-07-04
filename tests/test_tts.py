import asyncio
import sys
import types

from src.config import settings
from src.tts import CartesiaTTS


class FakeCartesiaOutput:
    def __init__(self, audio):
        self.audio = audio


class FakeCartesiaWebSocket:
    async def send(self, **kwargs):
        FakeAsyncCartesia.calls.append(kwargs)

        async def chunks():
            yield FakeCartesiaOutput(b"abc")
            yield FakeCartesiaOutput(b"")
            yield FakeCartesiaOutput(b"def")

        return chunks()


class FakeCartesiaTTSResource:
    def __init__(self):
        self.websocket_calls = 0

    async def websocket(self):
        self.websocket_calls += 1
        return FakeCartesiaWebSocket()


class FakeAsyncCartesia:
    calls = []
    instances = []

    def __init__(self, api_key):
        self.api_key = api_key
        self.tts = FakeCartesiaTTSResource()
        self.closed = False
        self.instances.append(self)

    async def close(self):
        self.closed = True


def test_cartesia_tts_reuses_websocket_until_close(monkeypatch):
    fake_cartesia = types.ModuleType("cartesia")
    fake_cartesia.AsyncCartesia = FakeAsyncCartesia
    monkeypatch.setitem(sys.modules, "cartesia", fake_cartesia)
    monkeypatch.setattr(settings, "cartesia_api_key", "test-key")
    monkeypatch.setattr(settings, "cartesia_voice_id", "voice-id")
    monkeypatch.setattr(settings, "output_sample_rate", 24000)
    FakeAsyncCartesia.calls.clear()
    FakeAsyncCartesia.instances.clear()

    async def run():
        tts = CartesiaTTS()
        first = [chunk async for chunk in tts.synth_stream("hello")]
        second = [chunk async for chunk in tts.synth_stream("again")]
        assert not FakeAsyncCartesia.instances[0].closed
        assert FakeAsyncCartesia.instances[0].tts.websocket_calls == 1
        await tts.close()
        return first, second

    first, second = asyncio.run(run())

    assert first == [b"abc", b"def"]
    assert second == [b"abc", b"def"]
    assert FakeAsyncCartesia.instances[0].api_key == "test-key"
    assert FakeAsyncCartesia.instances[0].closed
    assert [call["transcript"] for call in FakeAsyncCartesia.calls] == ["hello", "again"]
    assert FakeAsyncCartesia.calls[0] == {
        "model_id": "sonic-3",
        "transcript": "hello",
        "voice": {"id": "voice-id"},
        "output_format": {
            "container": "raw",
            "encoding": "pcm_s16le",
            "sample_rate": 24000,
        },
        "stream": True,
    }
