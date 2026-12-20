import sys,json
from cache import SemanticCache
cache=SemanticCache()
cache.add("How should I prepare DSA for placements?","Practice arrays, hashing, trees, graphs and DP daily with mock interviews.")
cache.add("What IELTS score is needed for MS abroad?","Target IELTS 7.0 overall with no band below 6.5.")
q=" ".join(sys.argv[1:]) or "How do I prepare DSA for placement interviews?"
print(json.dumps(cache.get(q),indent=2))
