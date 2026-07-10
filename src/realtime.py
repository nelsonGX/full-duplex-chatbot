'''OpenAI Realtime speech-to-speech backend.

The backend receives the same microphone stream as the local perception stack,
but local VAD, turn prediction, and the addressee gate remain authoritative.
Audio is committed and a response is created only after Floor approves a turn.
'''
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from collections import deque
from dataclasses import dataclass
from typing import AsyncIterator

import numpy as np

from .bus import EventBus
from .config import settings
from .context import PERSONA
from .events import MicFrame, T, VadEvent
from .logging_setup import get_logger
from .tools import TOOLS, dispatch

log = get_logger('openai_realtime')

_REALTIME_RATE = 24_000

_REALTIME_RULES = '''

# Reasoning
- Respond quickly to direct conversational turns.
- Use deeper reasoning only for multi-step questions or tool decisions.
- Never reveal private reasoning.

# Preambles
- Use one short preamble only before a tool call or noticeable multi-step task.
- Skip preambles for direct answers, unclear audio, background speech, and side conversation.

# Unclear Audio
- If the audio is unclear, ask one brief clarification question instead of guessing.
- Do not infer missing names, numbers, or commands.

# Tools
- Use only the tools provided in the session.
- Do not claim a tool action succeeded until its result is returned.
'''


class RealtimeUnavailable(RuntimeError):
    '''The experimental backend cannot serve the current turn.'''


@dataclass(slots=True)
class RealtimeOutput:
    pcm: bytes = b''
    transcript_delta: str = ''


def resample_pcm16(pcm: bytes, source_rate: int, target_rate: int) -> bytes:
    '''Resample mono PCM16 with linear interpolation.'''
    if not pcm or source_rate == target_rate:
        return pcm
    samples = np.frombuffer(pcm, dtype='<i2')
    if samples.size < 2:
        return pcm
    output_size = round(samples.size * target_rate / source_rate)
    source_x = np.arange(samples.size, dtype=np.float64)
    target_x = np.arange(output_size, dtype=np.float64) * source_rate / target_rate
    target_x = np.minimum(target_x, samples.size - 1)
    output = np.interp(target_x, source_x, samples).round().astype('<i2')
    return output.tobytes()


def _openai_tools() -> list[dict]:
    return [
        {
            'type': 'function',
            'name': tool['name'],
            'description': tool['description'],
            'parameters': tool['input_schema'],
        }
        for tool in TOOLS
    ]


class OpenAIRealtime:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        frame_count = max(1, settings.openai_realtime_preroll_ms // settings.frame_ms)
        self._preroll: deque[bytes] = deque(maxlen=frame_count)
        self._ready = asyncio.Event()
        self._audio_complete = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._response_queue: asyncio.Queue[dict] | None = None
        self._ws = None
        self._stopping = False
        self._capturing = False
        self._turn_has_audio = False
        self._active_response = False
        self._response_item_id: str | None = None
        self._response_content_index = 0

    def session_update(self) -> dict:
        return {
            'type': 'session.update',
            'session': {
                'type': 'realtime',
                'model': settings.openai_realtime_model,
                'output_modalities': ['audio'],
                'instructions': PERSONA + _REALTIME_RULES,
                'reasoning': {'effort': settings.openai_realtime_reasoning_effort},
                'audio': {
                    'input': {
                        'format': {'type': 'audio/pcm', 'rate': _REALTIME_RATE},
                        'turn_detection': None,
                    },
                    'output': {
                        'format': {'type': 'audio/pcm'},
                        'voice': settings.openai_realtime_voice,
                    },
                },
                'tools': _openai_tools(),
                'tool_choice': 'auto',
            },
        }

    async def run(self) -> None:
        capture = asyncio.create_task(self._capture_audio())
        vad = asyncio.create_task(self._watch_vad())
        try:
            await self._connection_loop()
        finally:
            capture.cancel()
            vad.cancel()
            await asyncio.gather(capture, vad, return_exceptions=True)

    async def _connection_loop(self) -> None:
        from websockets.asyncio.client import connect

        delay = 1.0
        url = f'wss://api.openai.com/v1/realtime?model={settings.openai_realtime_model}'
        headers = {'Authorization': f'Bearer {settings.openai_api_key}'}
        while not self._stopping:
            try:
                async with connect(
                    url,
                    additional_headers=headers,
                    max_size=None,
                    ping_interval=20,
                    ping_timeout=20,
                ) as ws:
                    self._ws = ws
                    await self._send(self.session_update())
                    log.info('realtime_connected', model=settings.openai_realtime_model)
                    delay = 1.0
                    await self._receive(ws)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning('realtime_connection_error', err=str(exc), retry_s=delay)
                self._fail_active_response(str(exc))
                if not self._stopping:
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 10.0)
            finally:
                self._ready.clear()
                self._ws = None

    async def _receive(self, ws) -> None:
        async for raw in ws:
            event = json.loads(raw)
            kind = event.get('type', '')
            if kind == 'session.updated':
                self._ready.set()
                continue
            if kind == 'error':
                error = event.get('error', {})
                message = error.get('message', str(error))
                log.warning('realtime_api_error', err=message, event_id=event.get('event_id'))
                self._fail_active_response(message)
                continue
            queue = self._response_queue
            if queue is not None and (
                kind.startswith('response.') or kind == 'conversation.item.truncated'
            ):
                await queue.put(event)

    async def _capture_audio(self) -> None:
        async for event in self.bus.subscribe(T.MIC_FRAME):
            assert isinstance(event, MicFrame)
            self._preroll.append(event.pcm)
            if self._capturing and self._ready.is_set():
                await self._append_audio(event.pcm)

    async def _watch_vad(self) -> None:
        async for event in self.bus.subscribe(T.VAD):
            assert isinstance(event, VadEvent)
            if event.kind == 'speech_start':
                self._audio_complete.clear()
                self._turn_has_audio = False
                if self._ready.is_set():
                    await self._send({'type': 'input_audio_buffer.clear'})
                    for pcm in list(self._preroll):
                        await self._append_audio(pcm)
                self._capturing = True
            else:
                self._capturing = False
                self._audio_complete.set()

    async def _append_audio(self, pcm: bytes) -> None:
        converted = resample_pcm16(pcm, settings.input_sample_rate, _REALTIME_RATE)
        await self._send(
            {
                'type': 'input_audio_buffer.append',
                'audio': base64.b64encode(converted).decode('ascii'),
            }
        )
        self._turn_has_audio = True

    async def wait_ready(self, timeout: float | None = None) -> bool:
        timeout = settings.openai_realtime_connect_timeout_s if timeout is None else timeout
        try:
            await asyncio.wait_for(self._ready.wait(), timeout)
            return True
        except TimeoutError:
            return False

    async def discard_turn(self) -> None:
        self._capturing = False
        self._turn_has_audio = False
        self._audio_complete.clear()
        if self._ready.is_set():
            await self._send({'type': 'input_audio_buffer.clear'})

    async def respond(self) -> AsyncIterator[RealtimeOutput]:
        if not await self.wait_ready():
            raise RealtimeUnavailable('Realtime connection was not ready')
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._audio_complete.wait(), 0.5)
        if not self._turn_has_audio:
            raise RealtimeUnavailable('Realtime input buffer has no speech audio')

        self._response_queue = asyncio.Queue()
        self._active_response = True
        self._response_item_id = None
        self._response_content_index = 0
        await self._send({'type': 'input_audio_buffer.commit'})
        await self._send({'type': 'response.create'})
        self._turn_has_audio = False
        self._audio_complete.clear()

        response_had_transcript = False
        try:
            while self._active_response:
                event = await self._response_queue.get()
                kind = event.get('type', '')
                if kind == '_local.error':
                    raise RealtimeUnavailable(event['message'])
                if kind == 'response.output_audio.delta':
                    self._response_item_id = event.get('item_id', self._response_item_id)
                    self._response_content_index = event.get('content_index', 0)
                    yield RealtimeOutput(pcm=base64.b64decode(event.get('delta', '')))
                elif kind == 'response.output_audio_transcript.delta':
                    response_had_transcript = True
                    yield RealtimeOutput(transcript_delta=event.get('delta', ''))
                elif kind == 'response.done':
                    response = event.get('response', {})
                    if response.get('status') not in (None, 'completed'):
                        details = response.get('status_details', {})
                        raise RealtimeUnavailable(
                            f'Realtime response ended with {response.get(status)}: {details}'
                        )
                    if not response_had_transcript:
                        transcript = self._response_transcript(response)
                        if transcript:
                            yield RealtimeOutput(transcript_delta=transcript)
                    if await self._handle_tool_calls(response):
                        response_had_transcript = False
                        continue
                    self._active_response = False
        finally:
            self._response_queue = None
            self._active_response = False

    @staticmethod
    def _response_transcript(response: dict) -> str:
        parts = []
        for item in response.get('output', []):
            for content in item.get('content', []):
                if content.get('transcript'):
                    parts.append(content['transcript'])
        return ''.join(parts)

    async def _handle_tool_calls(self, response: dict) -> bool:
        calls = [item for item in response.get('output', []) if item.get('type') == 'function_call']
        if not calls:
            return False
        for call in calls:
            try:
                arguments = json.loads(call.get('arguments') or '{}')
            except json.JSONDecodeError:
                arguments = {}
            result = await dispatch(call.get('name', ''), arguments)
            log.info('realtime_tool_call', tool=call.get('name'), input=arguments)
            await self._send(
                {
                    'type': 'conversation.item.create',
                    'item': {
                        'type': 'function_call_output',
                        'call_id': call['call_id'],
                        'output': result,
                    },
                }
            )
        await self._send({'type': 'response.create'})
        return True

    async def cancel(self, played_ms: int) -> None:
        if not self._ready.is_set() or not self._active_response:
            return
        await self._send({'type': 'response.cancel'})
        if self._response_item_id:
            await self._send(
                {
                    'type': 'conversation.item.truncate',
                    'item_id': self._response_item_id,
                    'content_index': self._response_content_index,
                    'audio_end_ms': max(0, int(played_ms)),
                }
            )
        self._active_response = False

    async def _send(self, event: dict) -> None:
        ws = self._ws
        if ws is None:
            raise RealtimeUnavailable('Realtime WebSocket is disconnected')
        async with self._send_lock:
            await ws.send(json.dumps(event))

    def _fail_active_response(self, message: str) -> None:
        if self._response_queue is not None:
            self._response_queue.put_nowait({'type': '_local.error', 'message': message})

    async def close(self) -> None:
        self._stopping = True
        ws = self._ws
        if ws is not None:
            await ws.close()
