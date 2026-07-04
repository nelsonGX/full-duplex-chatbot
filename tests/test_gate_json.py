import asyncio
from src.bus import EventBus
from src.gate import Gate
from src.events import GateDecision


def _g():
    return Gate(EventBus())


def test_valid_json_parses():
    d = _g()._parse('{"addressed_to_me": 0.9, "action": "respond", "reason": "name"}')
    assert d and d.action == "respond" and d.addressed_to_me == 0.9


def test_json_with_surrounding_prose():
    d = _g()._parse('Here you go: {"addressed_to_me":0.2,"action":"ignore","reason":"two humans"} done')
    assert d and d.action == "ignore"


def test_invalid_action_falls_back_to_listen():
    d = _g()._parse('{"addressed_to_me": 0.5, "action": "banana", "reason": "x"}')
    assert d and d.action == "continue_listening"


def test_broken_json_returns_none():
    assert _g()._parse("not json at all") is None
    assert _g()._parse('{"addressed_to_me": "high"}') is None  # wrong type + missing action


def test_addressed_clamped():
    d = _g()._parse('{"addressed_to_me": 1.7, "action": "respond", "reason": "x"}')
    assert d.addressed_to_me == 1.0


def test_wake_name_heuristic():
    g = _g()
    d = g._heuristic("hey robot what time is it")
    assert d.action == "respond" and d.addressed_to_me >= 0.8


def test_quick_addressed_does_not_match_hi_inside_him():
    g = _g()
    assert not g.quick_addressed("so anyway i told him it was fine")


def test_quick_addressed_recognizes_direct_chinese_prompt():
    g = _g()
    assert g.quick_addressed("Hello\uff0c\u4f60\u559c\u6b61\u5403\u9ea5\u7576\u52de\u55ce\uff1f")


def test_precomputed_gate_is_reused_for_matching_final():
    async def go():
        g = _g()
        g._partial_gate_text = "robot what time is"
        g._partial_gate_task = asyncio.create_task(
            asyncio.sleep(0, result=GateDecision(0.9, "respond", "precomputed"))
        )
        return await g._decide_final("robot what time is it")

    d = asyncio.run(go())
    assert d.action == "respond"
    assert d.reason == "precomputed"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("gate json ok")
