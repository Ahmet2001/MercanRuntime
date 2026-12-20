#!/usr/bin/env python3
"""FP32 native CLI parity against a direct PyTorch implementation of run 1717933."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_gulec import load_checkpoint, export, D, L, H

@torch.no_grad()
def reference(s, units):
    eps = torch.finfo(torch.float32).eps
    def norm(x, w): return F.rms_norm(x, (D,), w, eps)
    rows = []
    for roots, morphs in units:
        r = (s["lex.emb.weight"][roots] * s["lex.cst.sign_masks"][:len(roots)]).sum(0) / len(roots)**.5
        r = norm(r, s["lex.cst.root_norm.weight"])
        if morphs:
            m = s["lex.cst.morph.weight"][[i+1 for i in morphs]]
            m = (m * (1+torch.arange(len(morphs))[:,None]/16)).sum(0)/len(morphs)**.5
            r = norm(r+m, s["lex.cst.out_norm.weight"])
        rows.append(r)
    x = torch.stack(rows)
    phase = torch.arange(len(units))[:,None] / (10000**(torch.arange(0,64,2).float()/64))
    c, sn = phase.cos()[:,None,:], phase.sin()[:,None,:]
    def rope(t):
        a,b = t.chunk(2,dim=-1)
        return torch.cat((a*c-b*sn,b*c+a*sn),dim=-1)
    for i in range(L):
        p=f"backbone.layers.{i}."
        q,k,v=F.linear(norm(x,s[p+"n1.weight"]),s[p+"qkv.weight"]).reshape(-1,3,H,64).unbind(1)
        q,k=rope(q),rope(k)
        y=F.scaled_dot_product_attention(q.transpose(0,1),k.transpose(0,1),v.transpose(0,1),is_causal=False)
        x=x+F.linear(y.transpose(0,1).reshape(-1,D),s[p+"o.weight"])
        x=x+F.linear(F.gelu(F.linear(norm(x,s[p+"n2.weight"]),s[p+"ff1.weight"]),approximate="tanh"),s[p+"ff2.weight"])
    return norm(x,s["backbone.norm.weight"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("mercan",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    s=load_checkpoint(args.checkpoint)
    with tempfile.TemporaryDirectory() as td:
        model=Path(td)/"test.gulec"
        export(s,model)
        for units in [ [([9],[])], [([9],[]),([11,12],[0,336]),([9],[]),([31999],[2,2])],
                       [([2]*64,[1,5]),([9],[])] ]:
            inp=Path(td)/"units.txt"
            inp.write_text("".join(" ".join(map(str,r))+" | "+" ".join(map(str,m))+"\n" for r,m in units))
            y=torch.tensor(json.loads(subprocess.check_output([str(args.mercan.resolve()),"gulec",str(model),str(inp)],text=True)))
            expected=reference(s,units)
            assert y.shape==expected.shape and torch.isfinite(y).all()
            torch.testing.assert_close(y,expected,rtol=0.003,atol=0.003)
            print("GULEC_PARITY_PASS",len(units),float((y-expected).abs().max()))
        for invalid in ["32000 |\n","9 | 337\n"," | 1\n"]:
            inp.write_text(invalid)
            assert subprocess.run([str(args.mercan.resolve()),"gulec",str(model),str(inp)],capture_output=True).returncode!=0
if __name__=="__main__":
    main()
