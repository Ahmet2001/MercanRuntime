"""Compare exported model with immutable training/inference reference on real prompts."""
import argparse,json,math,time
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from experiments.root_inference import RopeCache,Decode,embed_g
from experiments.time_to_quality import scale_init,SCALES
from experiments.optimized_encoder import install_signs,RaggedCausalRoPE
from experiments.root_conditioned_pilot import RootConditioner
from src.training.mixed_v4_stream import parse,flatten
def embed(s,units):
    r=[list(a) for a,b in units];m=[list(b) for a,b in units]
    if all(len(x)==1 and not y for x,y in zip(r,m)):
        return s.singleton(torch.tensor([x[0] for x in r],device="cuda"))
    nr=max(map(len,r));nm=max(1,max(map(len,m)))
    tens=lambda q:torch.tensor(q,device="cuda",dtype=torch.long)
    return s.compose(tens([x+[0]*(nr-len(x)) for x in r]),tens(list(map(len,r))),tens([x+[0]*(nm-len(x)) for x in m]),tens(list(map(len,m))))
def score(a,b):
    a=a.float();b=b.float()
    return {"rms_relative":float((a-b).square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-8)),"cosine_min":float(F.cosine_similarity(a,b,dim=-1).min()),"max_abs":float((a-b).abs().max())}
def main():
    p=argparse.ArgumentParser()
    for k in ("model","checkpoint","mapping","prompts","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    s=torch.jit.load(str(a.model),map_location="cuda").eval()
    mapping=json.loads(a.mapping.read_text());mm={k:torch.tensor(mapping[k],dtype=torch.long) for k in ("old_to_new","flags","spaced")}
    g,_=scale_init("full_bag",SCALES["300m"],mapping)
    install_signs(g.compiler);g.backbone=RaggedCausalRoPE(g.backbone);g.decoder.root_conditioner=RootConditioner(896).cuda()
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True,mmap=True);g.load_state_dict(ck["model"],strict=True);del ck;g.eval()
    dec=Decode(g,"gulec");docs=json.loads(a.prompts.read_text())
    report={"status":"RUNNING","cst":[],"prompts":[]}
    def write():a.out.write_text(json.dumps(report,indent=2))
    with torch.inference_mode():
        for units in [[((1,),())],[((396,),())],[((396,677),())],[((396,),(174,6))],[((396,677),(5,))]]:
            got=embed(s,units)
            with torch.autocast("cuda",dtype=torch.bfloat16):ref=embed_g(g,units,mm)
            sc=score(got,ref);report["cst"].append(sc)
            assert sc["rms_relative"]<.001,sc
        for i,d in enumerate(docs):
            units=[((1,),()),*parse(d["ids"])]
            cap=len(units)+12;kv=s.cache(cap);refkv=RopeCache(g.backbone,cap)
            new=s(embed(s,units),*kv,0)
            with torch.autocast("cuda",dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                old=refkv.prefill(embed_g(g,units,mm))
            q={"prompt":d["text"],"prefill":score(new,old),"steps":[]}
            assert q["prefill"]["rms_relative"]<.025,q["prefill"]
            pos=len(units);h=new[0,-1];c=old[0,-1];rng=torch.Generator(device="cuda").manual_seed(123)
            for j in range(12):
                r,m=s.predict(h,0.,40);got=flatten([(tuple(r.tolist()),tuple(m.tolist()))])
                with torch.autocast("cuda",dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):ref,_=dec(c,"greedy",rng)
                sim=score(h,c)
                q["steps"].append({"pos":pos,"match":got==ref,"got":got,"ref":ref,**sim})
                # Feed the SAME reference-generated unit to both caches even when an argmax ties.
                unit=parse(ref)
                h=s(embed(s,unit),*kv,pos)[0,-1]
                with torch.autocast("cuda",dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):c=refkv.step(embed_g(g,unit,mm))[0,-1]
                pos+=1
            report["prompts"].append(q)
            print("PARITY_PROMPT",i,sum(x["match"] for x in q["steps"]),len(q["steps"]),q["prefill"],flush=True);write()
        trials=[x for q in report["prompts"] for x in q["steps"]]
        report.update(status="PASS",id_matches=sum(x["match"] for x in trials),id_trials=len(trials),max_relative_rms=max(x["rms_relative"] for x in trials))
        if report["id_matches"]!=len(trials) or report["max_relative_rms"]>.025:report["status"]="FAIL"
        write();print("PARITY",report["status"],report["id_matches"],report["id_trials"],report["max_relative_rms"],flush=True)
        assert report["status"]=="PASS",report["status"]
if __name__=="__main__":main()
