import asyncio
import base64
import json

import numpy as np

from src.bus import EventBus
from src.config import settings
from src.context import Context
from src.events import GateDecision
from src.floor import Floor
from src.realtime import (
    OpenAIRealtime,
    RealtimeOutput,
    RealtimeUnavailable,
    resample_pcm16,
)


class FakeWebSocket:
    def __init__(self):
        self.sent = []
        self.closed = False

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    async def close(self):
        self.closed = True


def ready_backend():
    backend = OpenAIRealtime(EventBus())
    backend._ws = FakeWebSocket()
    backend._ready.set()
    backend._audio_complete.set()
    backend._turn_has_audio = True
    return backend


def test_resample_pcm16_16k_to_24k():
    source = np.arange(320, dtype='<i2').tobytes()

    output = resample_pcm16(source, 16_000, 24_000)

    assert len(output) == 480 * 2
    assert np.frombuffer(output, dtype='<i2')[0] == 0


def test_session_keeps_local_floor_authoritative(monkeypatch):
    monkeypatch.setattr(settings, 'openai_realtime_model', 'gpt-realtime-2.1')
    monkeypatch.setattr(settings, 'openai_realtime_reasoning_effort', 'low')

    session = OpenAIRealtime(EventBus()).session_update()['session']

    assert session['audio']['input']['turn_detection'] is None
    assert session['output_modalities'] == ['audio']
    assert session['reasoning'] == {'effort': 'low'}
    assert session['audio']['input']['format']['rate'] == 24_000
    assert session['tools'][0]['type'] == 'function'
    assert 'parameters' in session['tools'][0]


def test_response_stream_commits_audio_and_decodes_output():
    async def go():
        backend = ready_backend()

        async def server_events():
            while backend._response_queue is None:
                await asyncio.sleep(0)
            await backend._response_queue.put(
                {
                    'type': 'response.output_audio.delta',
                    'item_id': 'item-1',
                    'content_index': 0,
                    'delta': base64.b64encode(b'pcm').decode('ascii'),
                }
            )
            await backend._response_queue.put(
                {'type': 'response.output_audio_transcript.delta', 'delta': 'hello'}
            )
            await backend._response_queue.put(
                {'type': 'response.done', 'response': {'status': 'completed', 'output': []}}
            )

        producer = asyncio.create_task(server_events())
        output = [event async for event in backend.respond()]
        await producer
        return backend, output

    backend, output = asyncio.run(go())

    assert [event.pcm for event in output if event.pcm] == [b'pcm']
    assert ''.join(event.transcript_delta for event in output) == 'hello'
    assert [event['type'] for event in backend._ws.sent[:2]] == [
        'input_audio_buffer.commit',
        'response.create',
    ]


def test_cancel_truncates_at_playback_position():
    async def go():
        backend = ready_backend()
        backend._active_response = True
        backend._response_item_id = 'item-1'
        backend._response_content_index = 0
        await backend.cancel(125)
        return backend._ws.sent

    sent = asyncio.run(go())

    assert sent[0] == {'type': 'response.cancel'}
    assert sent[1] == {
        'type': 'conversation.item.truncate',
        'item_id': 'item-1',
        'content_index': 0,
        'audio_end_ms': 125,
    }


class NativeRealtime:
    def __init__(self):
        self.responded = 0
        self.discarded = 0

    async def respond(self):
        self.responded += 1
        yield RealtimeOutput(transcript_delta='native reply')
        yield RealtimeOutput(pcm=b'\x00\x00' * 240)

    async def discard_turn(self):
        self.discarded += 1

    async def cancel(self, played_ms):
        pass


class FailingRealtime(NativeRealtime):
    async def respond(self):
        raise RealtimeUnavailable('offline')
        yield


class UnusedSpec:
    def __init__(self, ctx=None):
        self.finalized = 0
        self.ctx = ctx

    async def on_partial(self, text):
        pass

    async def finalize(self, final_text):
        self.finalized += 1
        if self.ctx is not None:
            self.ctx.add_user(final_text)
        yield 'cascade reply'


class ImmediatePlayer:
    async def play(self, pcm):
        future = asyncio.get_running_loop().create_future()
        future.set_result(True)
        return future

    async def cancel(self):
        pass


class UnusedTTS:
    async def synth(self, text):
        return b'\x00\x00' * 240


def test_floor_uses_native_audio_after_gate_approval():
    async def go():
        bus = EventBus()
        ctx = Context()
        realtime = NativeRealtime()
        spec = UnusedSpec(ctx)
        floor = Floor(
            bus,
            ctx,
            gate=None,
            speculator=spec,
            tts=UnusedTTS(),
            player=ImmediatePlayer(),
            realtime=realtime,
        )
        floor._final = 'robot hello'
        floor._turn_ready = True
        floor._gate = GateDecision(0.9, 'respond', 'wake name')
        await floor._maybe_speak()
        await floor._speak_task
        return ctx, realtime, spec

    ctx, realtime, spec = asyncio.run(go())

    assert realtime.responded == 1
    assert spec.finalized == 0
    assert [(turn.role, turn.text) for turn in ctx.history] == [
        ('user', 'robot hello'),
        ('assistant', 'native reply'),
    ]


def test_floor_falls_back_before_realtime_playback():
    async def go():
        bus = EventBus()
        ctx = Context()
        spec = UnusedSpec(ctx)
        floor = Floor(
            bus,
            ctx,
            gate=None,
            speculator=spec,
            tts=UnusedTTS(),
            player=ImmediatePlayer(),
            realtime=FailingRealtime(),
        )
        floor._final = 'robot hello'
        floor._turn_ready = True
        floor._gate = GateDecision(0.9, 'respond', 'wake name')
        await floor._maybe_speak()
        await floor._speak_task
        return ctx, spec

    ctx, spec = asyncio.run(go())

    assert spec.finalized == 1
    assert [(turn.role, turn.text) for turn in ctx.history] == [
        ('user', 'robot hello'),
        ('assistant', 'cascade reply'),
    ]
