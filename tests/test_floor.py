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


class OneClauseSpec:
    def __init__(self):
        self.finalized = []

    async def finalize(self, final_text):
        self.finalized.append(final_text)
        yield f"reply to {final_text}"

    async def on_partial(self, text):
        pass


class BlockingPlayer(FakePlayer):
    def __init__(self):
        super().__init__()
        self.futures = []

    async def play(self, pcm):
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self.futures.append(fut)
        return fut

    def finish_next(self):
        for fut in self.futures:
            if not fut.done():
                fut.set_result(True)
                return
        raise AssertionError("no pending playback future")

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


def test_turn_arriving_while_speaking_is_not_cleared():
    async def wait_for(predicate):
        for _ in range(50):
            if predicate():
                return
            await asyncio.sleep(0)
        raise AssertionError("timed out waiting for condition")

    async def go():
        bus = EventBus()
        ctx = Context()
        spec = OneClauseSpec()
        player = BlockingPlayer()
        f = Floor(bus, ctx, gate=None, speculator=spec, tts=FakeTTS(), player=player)
        f._final = "first turn"
        f._turn_ready = True
        f._gate = GateDecision(0.9, "respond", "first")
        await f._maybe_speak()
        first_task = f._speak_task
        await wait_for(lambda: len(player.futures) == 1)

        f._final = "second turn"
        f._turn_ready = True
        f._gate = GateDecision(0.9, "respond", "second")
        await f._maybe_speak()
        assert f._speak_task is first_task

        player.finish_next()
        await first_task
        await wait_for(lambda: f._speak_task is not None)
        second_task = f._speak_task
        await wait_for(lambda: len(player.futures) == 2)
        player.finish_next()
        await second_task
        return spec.finalized, ctx

    finalized, ctx = asyncio.run(go())
    assert finalized == ["first turn", "second turn"]
    assert sum(1 for t in ctx.history if t.role == "assistant") == 2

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
