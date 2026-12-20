import json,sys,statistics
from pathlib import Path
out=Path(sys.argv[1])
labels=["jni_1","aot_1","aot_2","jni_2"]
rows={}
for label in labels:
 r={}
 for l in (out/label/"trials.tsv").read_text().splitlines():
  if not l.startswith("TRIAL\t"):continue
  q=l.split("\t");k=tuple(q[1:5]);assert len(q)==17 and k not in r
  r[k]=q
 assert len(r)==48,(label,len(r));rows[label]=r
ref=rows[labels[0]]
for label,r in rows.items():
 assert set(r)==set(ref)
 for k,q in r.items():
  assert all(q[i]==ref[k][i] for i in [5,6,7,11,12,13,14,15,16]),(label,k,"output/counter mismatch")
result={"status":"COMPLETE","trials":sum(map(len,rows.values())),"identical_trial_pairs":48*3,"metrics":{}}
for codec in ["jni","aot"]:
 rr=[q for label,r in rows.items() if label.startswith(codec) for q in r.values()]
 d={}
 for model in ["gulec","transformer"]:
  d[model]={}
  for mode in ["greedy","sample","pooled"]:
   a=[q for q in rr if q[1]==model and (mode=="pooled" or q[2]==mode)]
   s=lambda i:sum(float(q[i]) for q in a)
   d[model][mode]={"n":len(a),"bytes_s":1000*s(5)/s(8),"mean_ttft_ms":s(9)/len(a),"bpe_s":1000*s(6)/s(8)}
 result["metrics"][codec]=d
result["aot_vs_jni_pct"]={}
for model in ["gulec","transformer"]:
 result["aot_vs_jni_pct"][model]={m:100*(result["metrics"]["aot"][model][m]["bytes_s"]/result["metrics"]["jni"][model][m]["bytes_s"]-1) for m in ["greedy","sample","pooled"]}
(out/"paired_summary.json").write_text(json.dumps(result,indent=2))
print("AOT_PAIRED_COMPLETE",json.dumps(result),flush=True)
