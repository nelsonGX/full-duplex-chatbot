"""TTS. TTSProvider ABC + Cartesia Sonic streaming + edge-tts fallback.

We synthesize at clause granularity (the floor controller feeds one clause at a
time and checks for barge-in between clauses, so "finish the current clause" is
free). Output is 24 kHz mono s16le PCM.

edge-tts is the default no-key path; Cartesia is used when CARTESIA_API_KEY is set.
"""
from __future__ import annotations

from abc import ABC
from typing import AsyncIterator

from .config import settings
from .logging_setup import get_logger

log = get_logger("tts")


class TTSProvider(ABC):
    async def synth_stream(self, text: str) -> AsyncIterator[bytes]:
        """Yield 24 kHz mono s16le PCM chunks for `text`.

        Providers that cannot stream may implement only synth(); this default
        keeps simple fakes and degraded providers compatible.
        """
        pcm = await self.synth(text)
        if pcm:
            yield pcm

    async def synth(self, text: str) -> bytes:
        """Return 24 kHz mono s16le PCM for `text`."""
        chunks = bytearray()
        async for chunk in self.synth_stream(text):
            chunks.extend(chunk)
        return bytes(chunks)


class EdgeTTS(TTSProvider):
    """Free, no key. mp3 from Microsoft -> decoded to 24k PCM via miniaudio."""

    async def synth(self, text: str) -> bytes:
        import edge_tts
        mp3 = bytearray()
        comm = edge_tts.Communicate(text, settings.edge_tts_voice)
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                mp3.extend(chunk["data"])
        if not mp3:
            return b""
        try:
            import miniaudio
            dec = miniaudio.decode(bytes(mp3), output_format=miniaudio.SampleFormat.SIGNED16,
                                   nchannels=1, sample_rate=settings.output_sample_rate)
            return dec.samples.tobytes()
        except Exception as e:
            log.warning("miniaudio_missing", err=str(e), note="install miniaudio for edge-tts audio")
            return b""


class CartesiaTTS(TTSProvider):
    """Cartesia Sonic streaming. Requests raw s16le @ 24k so no decoding needed."""

    def __init__(self) -> None:
        self._client = None
        self._ws = None

    async def _websocket(self):
        from cartesia import AsyncCartesia
        if self._client is None:
            self._client = AsyncCartesia(api_key=settings.cartesia_api_key)
        if self._ws is None:
            self._ws = await self._client.tts.websocket()
        return self._ws

    async def synth_stream(self, text: str) -> AsyncIterator[bytes]:
        try:
            ws = await self._websocket()
        except Exception as e:
            log.warning("cartesia_sdk_missing", err=str(e))
            return
        try:
            stream = await ws.send(
                model_id="sonic-3",
                transcript=text,
                voice={"id": settings.cartesia_voice_id},
                output_format={"container": "raw", "encoding": "pcm_s16le",
                               "sample_rate": settings.output_sample_rate},
                stream=True,
            )
            async for out in stream:
                audio = getattr(out, "audio", None)
                if audio:
                    yield audio
        except Exception as e:
            log.warning("cartesia_error", err=str(e))
            self._ws = None

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
            self._ws = None


def make_tts() -> TTSProvider:
    if settings.cartesia_api_key:
        log.info("tts_provider", provider="cartesia")
        return CartesiaTTS()
    log.info("tts_provider", provider="edge-tts")
    return EdgeTTS()
