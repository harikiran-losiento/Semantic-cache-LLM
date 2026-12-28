# ⚡ SemanticCache — Cost-Saving Cache for LLM Apps

Hi, I’m Hari Kiran Mannava 👋

LLM apps get expensive when users ask the same question in different words. Instead of calling an LLM every time, SemanticCache embeds queries with TF-IDF, returns cached answers for semantically similar questions, and measures hit rate, latency saved, and estimated API cost saved.

## ✨ Features
- Semantic similarity search over cached Q&A
- Negation guard: a negated question never returns the non-negated answer (TF-IDF alone scored "How should I **NOT** prepare DSA…?" as a 1.0 match). The guard ranks all candidates above the threshold and skips ones that disagree on negation, so if both the positive and negated answers are cached, each query still gets its own
- Configurable similarity threshold
- Hit-rate, latency and cost-savings evaluation
- Streamlit demo + CLI
- No paid API required for the demo

## 🚀 Demo
```bash
pip install -r requirements.txt
python demo.py "How do I prepare for placements?"
python evaluate.py
streamlit run app.py
```

## 📊 Results
Demo evaluation on 6 queries: **cache hit rate = 66.67%, decision accuracy = 1.00, average lookup = 1.11 ms**. Estimated savings use stated assumptions in `results/metrics.json`; this is a demo-scale benchmark, not production traffic.

## ⚠️ Limitations
- TF-IDF matches shared words, not meaning: synonyms with no word overlap ("salary" vs "pay") will miss, and word order is ignored.
- The negation guard compares negation presence only; it does not understand scope ("not only DSA but also aptitude").
- The vectorizer refits on every `add()`, which is fine at demo scale but O(n) per insert; a production version would use fixed embeddings (e.g. sentence-transformers) with an ANN index and TTL/eviction.
