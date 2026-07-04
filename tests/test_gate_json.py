import asyncio

from src.bus import EventBus
from src.config import settings
from src.events import GateDecision
from src.gate import Gate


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
    assert _g()._parse('{"addressed_to_me": "high"}') is None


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


def test_quick_addressed_recognizes_chinese_question_without_english():
    g = _g()
    assert g.quick_addressed("\u4eca\u5929\u8fc7\u5f97\u597d\u5417\uff1f")


def test_quick_addressed_ignores_chinese_travel_statement():
    g = _g()
    assert not g.quick_addressed(
        "\u4eca\u5929\u53bb\u4e86\u597d\u591a\u5730\u65b9\u554a\uff0c\u521a\u4ece\u4e0a\u6d77\u56de\u6765\u3002"
    )


def test_quick_addressed_ignores_chinese_nothing_much_statement():
    g = _g()
    assert not g.quick_addressed("\u4e5f\u6ca1\u4ec0\u4e48\u4e8b\uff0c\u5c31\u662f\u53bb\u73a9\u3002")


def test_quick_addressed_ignores_chinese_preference_statement():
    g = _g()
    assert not g.quick_addressed("\u6211\u559c\u6b22\u4e0a\u6d77\u3002")


def test_no_signal_llm_response_is_capped_below_speak_threshold():
    async def go():
        g = _g()

        async def fake_call(text, attempt=0):
            return '{"addressed_to_me":0.75,"action":"respond","reason":"open to room"}'

        g._call_haiku = fake_call
        return await g._decide(
            "\u4eca\u5929\u53bb\u4e86\u597d\u591a\u5730\u65b9\u554a\uff0c\u521a\u4ece\u4e0a\u6d77\u56de\u6765\u3002"
        )

    d = asyncio.run(go())
    assert d.addressed_to_me < settings.addressed_respond_threshold
    assert d.action == "continue_listening"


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
