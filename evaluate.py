import json,os,time
from cache import SemanticCache
seed=[("How should I prepare DSA for placements?","DSA plan"),("What IELTS score is needed for MS abroad?","IELTS 7.0"),("How to build AIML projects for GitHub?","Build deployed projects with metrics"),("What CGPA is needed for dream companies?","Often 7.5+")]
queries=[("How do I prepare DSA for placement interviews?",True),("IELTS band required for masters abroad?",True),("Best AIML GitHub projects for placements?",True),("CGPA cutoff for dream company placement?",True),("Who won the cricket match yesterday?",False),("Best pizza near my hostel?",False)]
cache=SemanticCache(threshold=0.35)
for q,a in seed: cache.add(q,a)
start=time.perf_counter(); results=[cache.get(q) for q,_ in queries]; elapsed=time.perf_counter()-start
hits=sum(r["hit"] for r in results)
correct=sum(r["hit"]==expected for r,(_,expected) in zip(results,queries))
assumed_llm_cost=0.002; assumed_llm_latency=1.2
metrics={"queries":len(queries),"cache_hits":hits,"hit_rate":round(hits/len(queries),4),"decision_accuracy":round(correct/len(queries),4),"avg_cache_lookup_ms":round(elapsed/len(queries)*1000,3),"estimated_cost_saved_usd":round(hits*assumed_llm_cost,4),"estimated_latency_saved_seconds":round(hits*assumed_llm_latency,2),"assumptions":"$0.002 and 1.2s per avoided LLM call; demo-scale evaluation"}
os.makedirs("results",exist_ok=True); json.dump(metrics,open("results/metrics.json","w"),indent=2)
print(json.dumps(metrics,indent=2))
