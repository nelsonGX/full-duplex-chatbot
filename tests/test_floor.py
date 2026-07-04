import asyncio

from src.bus import EventBus
from src.context import Context
from src.events import GateDecision
from src.floor import Floor, is_backchannel


class FakeSpec:
    async def finalize(self, final_text):
        for clause in ["Sure thing.", "Here you go."]:
            yield clause

    async def on_partial(self, text):
        pass


class FakeTTS:
    async def synth(self, text):
        return b"\x00\x00" * 240  # 10ms of silence @ 24k


class FakePlayer:
    def __init__(self):
        self.cancelled = False

    async def play(self, pcm):
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        fut.set_result(not self.cancelled)  # True = fully played
        return fut

    async def cancel(self):
        self.cancelled = True


def _floor():
    bus = EventBus()
    ctx = Context()
    f = Floor(bus, ctx, gate=None, speculator=FakeSpec(), tts=FakeTTS(), player=FakePlayer())
    return f, ctx


def test_is_backchannel():
    assert is_backchannel("mm")
    assert is_backchannel("Yeah.")
    assert is_backchannel("嗯")
    assert not is_backchannel("no I disagree with that")


def test_ignore_when_not_addressed():
    async def go():
        f, ctx = _floor()
        f._final = "hey are you free tonight"
        f._turn_ready = True
        f._gate = GateDecision(0.2, "respond", "two humans")
        await f._maybe_speak()
        return f, ctx
    f, ctx = asyncio.run(go())
    from src.metrics import metrics
    assert metrics.ignored_turns >= 1
    assert f._final is None  # turn reset
    assert not any(t.role == "assistant" for t in ctx.history)


def test_speaks_when_addressed_and_turn_ready():
    async def go():
        f, ctx = _floor()
        f._final = "robot what time is it"
        f._turn_ready = True
        f._gate = GateDecision(0.9, "respond", "wake name")
        await f._maybe_speak()
        await f._speak_task  # let it finish speaking
        return f, ctx
    f, ctx = asyncio.run(go())
    assert f.state == Floor.LISTENING
    assert any(t.role == "assistant" and t.text for t in ctx.history)


def test_waits_for_all_three_signals():
    async def go():
        f, _ = _floor()
        f._final = "robot hello"          # have final...
        f._gate = GateDecision(0.9, "respond", "x")  # ...and gate...
        f._turn_ready = False             # ...but turn NOT confirmed
        await f._maybe_speak()
        return f
    f = asyncio.run(go())
    assert f._speak_task is None  # did not speak


def test_barge_sets_yielding_and_cancels():
    async def go():
        f, _ = _floor()
        f.state = Floor.SPEAKING
        f._spoken = ["Sure thing."]
        await f._do_barge("barge_in")
        return f
    f = asyncio.run(go())
    assert f._barge and f.state == Floor.YIELDING and f.player.cancelled


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("floor ok")
