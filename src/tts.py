"""TTS. TTSProvider ABC + Cartesia Sonic streaming + edge-tts fallback.

We synthesize at clause granularity (the floor controller feeds one clause at a
time and checks for barge-in between clauses, so "finish the current clause" is
free — no mid-stream cancel needed). Output is 24 kHz mono s16le PCM.

edge-tts is the default no-key path; Cartesia is used when CARTESIA_API_KEY is set.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from .config import settings
from .logging_setup import get_logger

log = get_logger("tts")


class TTSProvider(ABC):
    @abstractmethod
    async def synth(self, text: str) -> bytes:
        """Return 24 kHz mono s16le PCM for `text`."""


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

    async def synth(self, text: str) -> bytes:
        try:
            from cartesia import AsyncCartesia
        except Exception as e:
            log.warning("cartesia_sdk_missing", err=str(e))
            return b""
        client = AsyncCartesia(api_key=settings.cartesia_api_key)
        pcm = bytearray()
        try:
            ws = await client.tts.websocket()
            async for out in ws.send(
                model_id="sonic-3",
                transcript=text,
                voice={"id": settings.cartesia_voice_id},
                output_format={"container": "raw", "encoding": "pcm_s16le",
                               "sample_rate": settings.output_sample_rate},
                stream=True,
            ):
                if out.audio:
                    pcm.extend(out.audio)
        except Exception as e:
            log.warning("cartesia_error", err=str(e))
        finally:
            await client.close()
        return bytes(pcm)


def make_tts() -> TTSProvider:
    if settings.cartesia_api_key:
        log.info("tts_provider", provider="cartesia")
        return CartesiaTTS()
    log.info("tts_provider", provider="edge-tts")
    return EdgeTTS()
