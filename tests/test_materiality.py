from src.cognition import ClauseAggregator, content_tokens, is_material, similarity


def test_fillers_not_material():
    assert not is_material("what is the", "what is the um uh you know")
    assert not is_material("tell me about", "tell me about the")  # only stopword added


def test_new_content_is_material():
    assert is_material("what is the", "what is the weather today")  # +2 content tokens


def test_restart_is_material():
    # user abandoned the sentence and started over -> content set shrank
    assert is_material("book me a flight to paris", "actually cancel")


def test_content_tokens_strip_fillers():
    assert content_tokens("um so like the weather") == ["weather"]


def test_similarity_high_for_near_identical():
    assert similarity("whats the weather today", "what is the weather today") >= 0.8


def test_clause_aggregator_splits_on_punctuation():
    agg = ClauseAggregator()
    out = []
    for tok in ["Hello", " there", ", how", " are", " you", "?", " Good"]:
        out += agg.feed(tok)
    assert any("Hello there," in c for c in out)
    assert any("how are you?" in c for c in out)
    assert agg.flush() == "Good"



def test_clause_aggregator_flushes_partial_prefix():
    agg = ClauseAggregator()
    assert agg.feed("This is a slow") == []
    assert agg.flush_partial(8) == "This is a slow"
    assert agg.flush() == ""

def test_chinese_partials_are_material_without_spaces():
    assert content_tokens("你可以回答嗎")[:3] == ["你", "可", "以"]
    assert is_material("你可", "你可以回答嗎")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("materiality ok")
