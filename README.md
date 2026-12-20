# ⚡ SemanticCache — Cost-Saving Cache for LLM Apps

Hi, I’m Hari Kiran Mannava 👋

LLM apps get expensive when users ask the same question in different words. Instead of calling an LLM every time, SemanticCache embeds queries with TF-IDF, returns cached answers for semantically similar questions, and measures hit rate, latency saved, and estimated API cost saved.

## ✨ Features
- Semantic similarity search over cached Q&A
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
Demo evaluation on 6 queries: **cache hit rate = 66.67%, decision accuracy = 1.00, average lookup = 0.884 ms**. Estimated savings use stated assumptions in `results/metrics.json`; this is a demo-scale benchmark, not production traffic.
