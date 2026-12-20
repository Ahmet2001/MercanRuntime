import json,sys,statistics,collections
from pathlib import Path
out=Path(sys.argv[1]);rows=[]
keys="model mode repeat prompt bytes bpe units decode_ms ttft_ms prefill_ms prompt_positions morph_attempt morph_accepted morph_invalid output_hex trace".split()
for line in (out/"trials.tsv").read_text().splitlines():
    if not line.startswith("TRIAL\t"):continue
    vals=line.split("\t")[1:];assert len(vals)==len(keys);r=dict(zip(keys,vals))
    for k in keys[2:14]:r[k]=float(r[k]) if k.endswith("_ms") else int(r[k])
    r["output_text"]=bytes.fromhex(r["output_hex"]).decode("utf-8",errors="replace")
    rows.append(r)
assert len(rows)==48,len(rows)
for model in ("gulec","transformer"):
    for i in range(6):
        a=[r for r in rows if r["model"]==model and r["mode"]=="greedy" and r["prompt"]==i]
        assert len(a)==2 and a[0]["trace"]==a[1]["trace"],(model,i)
agg={}
for mode in ("greedy","sample"):
    agg[mode]={}
    for model in ("gulec","transformer"):
        rs=[r for r in rows if r["mode"]==mode and r["model"]==model];s=lambda k:sum(r[k] for r in rs)
        agg[mode][model]={"trials":len(rs),"bytes_s":1000*s("bytes")/s("decode_ms"),"bpe_s":1000*s("bpe")/s("decode_ms"),"units_s":1000*s("units")/s("decode_ms"),"mean_ttft_ms":statistics.mean(r["ttft_ms"] for r in rs),"median_ttft_ms":statistics.median(r["ttft_ms"] for r in rs),"mean_prefill_ms":statistics.mean(r["prefill_ms"] for r in rs),"mean_total_ms":statistics.mean(r["prefill_ms"]+r["decode_ms"] for r in rs),"mean_prompt_positions":statistics.mean(r["prompt_positions"] for r in rs),"morph_attempt":s("morph_attempt"),"morph_invalid":s("morph_invalid"),"total_bytes":s("bytes"),"total_decode_ms":s("decode_ms"),"utf8_replacements":sum(r["output_text"].count("\ufffd") for r in rs)}
(out/"summary.json").write_text(json.dumps({"status":"COMPLETE","aggregates":agg,"trials":rows},ensure_ascii=False,indent=2))
(out/"aggregates.json").write_text(json.dumps(agg,indent=2))
print("FAIR_BENCH_COMPLETE",json.dumps(agg),flush=True)
