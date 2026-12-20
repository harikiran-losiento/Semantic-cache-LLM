import streamlit as st
from cache import SemanticCache
st.title("SemanticCache for LLM Apps")
cache=SemanticCache(threshold=0.35)
cache.add("How should I prepare DSA for placements?","Practice arrays, hashing, trees, graphs and DP daily.")
cache.add("What IELTS score is needed for MS abroad?","Target IELTS 7.0 overall, no band below 6.5.")
q=st.text_input("Ask a question","How do I prepare DSA for placement interviews?")
if st.button("Check cache"): st.json(cache.get(q))
