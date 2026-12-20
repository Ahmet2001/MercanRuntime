import json, sys, time, hashlib, platform
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import train
import fast_cst
from backbone import RaggedBackbone
from data import load_manifest, to_device
# Reuse the pinned, checksummed real validation layout.
from inference_eval import read_val, unmasked
class Pack(nn.Module):
    def __init__(self, values):
        super().__init__()
        for k,v in values.items(): self.register_buffer(k,v.detach().contiguous().cpu())
    def forward(self,x): return x
def save(path, values):
    torch.jit.trace(Pack(values),torch.zeros(1),check_trace=False).save(str(path))
def clean(k): return k.replace(".","_")
@torch.inference_mode()
def main():
    src,pack,out=map(Path,sys.argv[1:4])
    torch.set_num_threads(4)
    torch.manual_seed(11)
    torch.backends.cuda.matmul.allow_tf32=True
    assert torch.cuda.device_count()==1 and "H200" in torch.cuda.get_device_name()
    print("GPU",torch.cuda.get_device_name(),torch.__version__,platform.node(),flush=True)
    print("ATEN_FLASH_SCHEMA",torch.ops.aten._flash_attention_forward.default._schema,flush=True)
    q=torch.randn(17,8,64,device="cuda",dtype=torch.bfloat16)
    cu=torch.tensor([0,5,17],device="cuda",dtype=torch.int32)
    a=torch.ops.aten._flash_attention_forward(q,q,q,cu,cu,12,12,0.,False,False)[0]
    assert a.shape==q.shape and a.isfinite().all()
    rows=read_val(pack,load_manifest(pack))
    groups=[]
    for w,n in ((1,32),(8,64),(32,256),(64,256),(128,256)):
        for i in range(0,n,w): groups.append((w,rows[i:i+w]))
    data={}
    meta=[]
    for i,(w,docs) in enumerate(groups):
        info=dict(index=i,docs=w,raw_bytes=sum(r["bytes"] for r in docs),raw_bpe=sum(len(r["bpe"]) for r in docs))
        for kind in ("bpe","native"):
            b=unmasked(docs,kind)
            info[kind+"_positions"]=b["units"]
            info[kind+"_maxlen"]=b["maxlen"]
            prefix=f"b{i}_{kind}_"
            for k in ("ids","pos","cu") if kind=="bpe" else ("pos","cu","lexical_inverse"):
                data[prefix+k]=b[k]
            if kind=="native":
                for k in ("root_ids","root_off","morph_ids","morph_off"):
                    data[prefix+k]=b["unique_lexical"][k]
            data[prefix+"maxlen"]=torch.tensor(b["maxlen"],dtype=torch.int64)
        meta.append(info)
    initial=train.LexicalComposer().eval().requires_grad_(False)
    for variant,kind in (("bpe_full","bpe"),("tfree_fused_full","native")):
        path=src/(variant+"_final.pt")
        ckpt=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        assert ckpt["variant"]==variant and ckpt["metrics"]["bpe_tokens"]==100011228
        state=ckpt["model"]
        print("CHECKPOINT",variant,len(state),sum(v.numel() for v in state.values()),flush=True)
        vals={clean(k):v for k,v in state.items()}
        save(out/(kind+"_weights.pt"),vals)
        # independent pinned eager reference, original FP32 parameters and BF16 autocast
        lex=nn.Embedding(32001,512,padding_idx=32000) if kind=="bpe" else initial.to_tfree()
        back=RaggedBackbone(dim=512,layers=10,heads=8,ff_dim=2048,mode="eager")
        lex.load_state_dict({k[4:]:v for k,v in state.items() if k.startswith("lex.")},strict=True)
        back.load_state_dict({k[9:]:v for k,v in state.items() if k.startswith("backbone.")},strict=True)
        lex=lex.cuda().eval();back=back.cuda().eval()
        for i,(w,docs) in enumerate(groups):
            b=to_device(unmasked(docs,kind))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                x=lex(b["ids"]) if kind=="bpe" else fast_cst.compose(lex,b)
                h=back(x,b["pos"],b["cu"],b["maxlen"])
                c=torch.cat([h.new_zeros((1,512),dtype=torch.float32),h.float().cumsum(0)])
                cu=b["cu"].long()
                y=F.normalize((c[cu[1:]]-c[cu[:-1]])/(cu[1:]-cu[:-1]).float()[:,None],dim=-1)
            assert y.shape==(w,512) and y.isfinite().all()
            # check every group pooled output and three hidden samples (first, mid, last).
            data[f"b{i}_{kind}_gold"]=y.cpu()
            data[f"b{i}_{kind}_hidden"]=h[[0,len(h)//2,len(h)-1]].float().cpu()
        del back,lex,ckpt,state,vals
        torch.cuda.empty_cache()
    save(out/"fixtures.pt",data)
    (out/"meta.json").write_text(json.dumps(meta,indent=2))
    with (out/"meta.tsv").open("w") as f:
        for m in meta:
            f.write("\t".join(str(m[k]) for k in ("index","docs","raw_bytes","raw_bpe","bpe_positions","native_positions"))+"\n")
    print("EXPORT_COMPLETE",len(groups),flush=True)
if __name__=="__main__": main()
