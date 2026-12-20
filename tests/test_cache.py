from cache import SemanticCache
def test_semantic_hit():
    c=SemanticCache(threshold=0.35)
    c.add("How should I prepare DSA for placements?","DSA plan")
    assert c.get("How do I prepare DSA for placement interviews?")["hit"] is True
