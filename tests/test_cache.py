import pytest

from cache import SemanticCache, has_negation


def make_cache():
    cache = SemanticCache(threshold=0.35)
    cache.add("How should I prepare DSA for placements?", "DSA plan")
    return cache


def test_semantic_hit():
    cache = make_cache()
    result = cache.get("How do I prepare DSA for placement interviews?")
    assert result["hit"] is True
    assert result["answer"] == "DSA plan"


def test_unrelated_question_misses():
    cache = make_cache()
    assert cache.get("Who won the cricket match yesterday?")["hit"] is False


def test_negated_question_does_not_return_opposite_answer():
    # Regression: "not" is a stop word, so this used to hit at similarity 1.0.
    cache = make_cache()
    result = cache.get("How should I NOT prepare DSA for placements?")
    assert result["hit"] is False
    assert result["reason"] == "negation_mismatch"


def test_contraction_negation_is_detected():
    cache = make_cache()
    result = cache.get("How shouldn't I prepare DSA for placements?")
    assert result["hit"] is False
    assert result["reason"] == "negation_mismatch"


def test_two_negated_questions_can_match():
    cache = SemanticCache(threshold=0.35)
    cache.add("What should I not do before placements?", "Avoid cramming")
    result = cache.get("What should I not do before placement interviews?")
    assert result["hit"] is True
    assert result["answer"] == "Avoid cramming"


def test_negation_guard_skips_to_agreeing_candidate():
    # Regression: the guard used to check only the single closest
    # question. With both a positive and a negated entry cached, a
    # negated query can tie with (or rank the positive entry first), and
    # the lookup returned a negation_mismatch miss even though the
    # negated answer was in the cache above the threshold.
    cache = SemanticCache(threshold=0.35)
    cache.add("How should I prepare DSA for placements?", "DSA plan")
    cache.add("How should I not prepare DSA?", "Avoid cramming DSA")
    result = cache.get("How should I not prepare DSA for placements?")
    assert result["hit"] is True
    assert result["answer"] == "Avoid cramming DSA"
    # The positive query still gets the positive answer, not the negated one.
    result = cache.get("How should I prepare DSA for placements?")
    assert result["hit"] is True
    assert result["answer"] == "DSA plan"


def test_has_negation_ignores_lookalike_words():
    assert has_negation("notebook") is False
    assert has_negation("I know this") is False
    assert has_negation("don't") is True
    assert has_negation("never again") is True


def test_stop_word_only_question_is_rejected_without_corrupting_cache():
    cache = make_cache()
    with pytest.raises(ValueError):
        cache.add("What is it?", "nothing")
    # The failed add must not leave a half-updated cache behind.
    assert len(cache.questions) == 1
    assert cache.get("How do I prepare DSA for placements?")["hit"] is True


def test_empty_question_or_answer_is_rejected():
    cache = SemanticCache()
    with pytest.raises(ValueError):
        cache.add("", "answer")
    with pytest.raises(ValueError):
        cache.add("How do I prepare DSA?", "  ")


def test_threshold_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        SemanticCache(threshold=1.5)
    with pytest.raises(ValueError):
        SemanticCache(threshold=-0.1)


def test_readding_question_updates_answer_instead_of_duplicating():
    cache = make_cache()
    cache.add("how should i prepare dsa for placements?", "Updated DSA plan")
    assert len(cache.questions) == 1
    result = cache.get("How should I prepare DSA for placements?")
    assert result["answer"] == "Updated DSA plan"


def test_empty_cache_returns_none_and_blank_query_misses():
    assert SemanticCache().get("anything") is None
    assert make_cache().get("What is it?")["hit"] is False
