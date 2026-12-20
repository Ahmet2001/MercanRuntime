#!/usr/bin/env python3
"""Export only immutable model weights. No optimizer and no Python dependency in native neural runtime."""
import argparse,hashlib,json
from pathlib import Path
import torch
from model import Gulec

def main():
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--dtype",choices=("bf16","fp32"),default="bf16")
    p.add_argument("--max-context",type=int,default=4096)
    a=p.parse_args()
    if a.output.exists():raise SystemExit("Refusing to overwrite export")
    torch.set_num_threads(2)
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True,mmap=True)
    if ck.get("architecture")!="combo_full_signed_rope_root_conditioned":raise ValueError("Unsupported checkpoint architecture")
    st=ck["model"]
    model=Gulec(st,ck["config"],torch.bfloat16 if a.dtype=="bf16" else torch.float32,a.max_context).eval()
    script=torch.jit.script(model)
    meta={"format":"gulec_vmtp_ts1","architecture":ck["architecture"],"config":list(ck["config"]),"step":ck["step"],"pack_hash":ck["pack_hash"],"mapping_hash":ck["mapping_hash"],"precision":a.dtype,"max_context":a.max_context,"lexical_vocab":32000,"morph_vocab":337,"decoder":"root-conditioned MAP counts, greedy or top-k sampled slot IDs, invalid morph fallback"}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(".tmp")
    torch.jit.save(script,str(tmp),_extra_files={"gulec_manifest.json":json.dumps(meta)})
    tmp.replace(a.output)
    a.output.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
    print("EXPORTED",a.output,meta,flush=True)
if __name__=="__main__":main()
