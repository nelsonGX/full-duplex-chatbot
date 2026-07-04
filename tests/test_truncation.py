from src.context import Context


def test_truncation_marker_injected():
    ctx = Context()
    ctx.add_user("what's the capital of france")
    ctx.add_assistant("The capital of France", truncated=True, heard="The capital of France")
    # last turn is the injected marker with exactly what the user heard
    marker = ctx.history[-1]
    assert marker.role == "user"
    assert "interrupted" in marker.text
    assert "The capital of France" in marker.text


def test_no_marker_when_not_truncated():
    ctx = Context()
    ctx.add_assistant("all done", truncated=False)
    assert "interrupted" not in ctx.history[-1].text


def test_perception_tail_capped_to_10():
    ctx = Context()
    for i in range(20):
        ctx.add_perception(f"gaze_{i}")
    assert len(ctx.perception_tail) == 10
    assert ctx.perception_tail[0] == "gaze_10"


def test_history_gets_cache_breakpoint():
    ctx = Context()
    ctx.add_user("hello")
    blocks = ctx.message_blocks(current_partial="and the weather")
    # few-shot examples come first (plain content), then history.
    # Last history msg carries cache_control; tail is a separate uncached block at the end.
    hist = blocks[-2]
    assert isinstance(hist["content"], list)
    assert hist["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[-1]["content"].endswith("and the weather")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("truncation ok")
