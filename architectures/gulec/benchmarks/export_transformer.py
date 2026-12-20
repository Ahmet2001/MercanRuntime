import sys,json,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from transformer import Transformer
from src.backbone.causal import CausalBackbone

ckpath,gmeta,pack,out=sys.argv[1:]
torch.set_num_threads(1)
ck=torch.load(ckpath,map_location="cpu",weights_only=True,mmap=True)
meta=json.load(open(gmeta))
assert ck["step"]==meta["step"]==4512
assert list(ck["config"])==meta["config"]
assert ck["pack_hash"]==meta["pack_hash"] and ck["mapping_hash"]==meta["mapping_hash"]
assert hashlib.sha256((Path(pack)/"manifest.json").read_bytes()).hexdigest()==ck["pack_hash"]
s=ck["model"];d,l,h,f=ck["config"];m=Transformer(s,ck["config"]).eval()
script=torch.jit.script(m)
torch.jit.save(script,out+"/transformer.pt")
docs=json.load(open(Path(pack)/"prompts.json"));assert len(docs)==6
with open(out+"/prompts.tsv","w") as fh:
    for i,q in enumerate(docs):
        fh.write(f'{i}\t{q["text"].encode().hex()}\t'+' '.join(map(str,q["bpe"]))+'\t'+' '.join(map(str,q["ids"]))+'\n')
# Independently compare full original FP32 weights/autocast reference to cached TorchScript.
ref=CausalBackbone(d,l,h,f,s["backbone.pos.weight"].shape[0]).eval()
ref.load_state_dict({k.removeprefix("backbone."):v for k,v in s.items() if k.startswith("backbone.")},strict=True)
ref=ref.cuda();lex=s["lexical.weight"].cuda();script=script.cuda()
nmatch=ntotal=0;maxerr=0.
with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    for q in docs:
        seq=torch.tensor([1,*q["bpe"]],device="cuda",dtype=torch.long)
        k,v=script.cache(512)
        y=script(script.singleton(seq),k,v,0)
        for j in range(12):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                yy=ref(lex[seq].unsqueeze(0))[:,-1]
                expected=F.linear(yy,lex[3:]).argmax(-1)+3
            actual=script.first_logits(y[:,-1]).argmax(-1)+3
            err=float((y[:,-1]-yy).float().square().mean().sqrt()/yy.float().square().mean().sqrt())
            maxerr=max(maxerr,err);nmatch+=int(torch.equal(expected,actual));ntotal+=1
            pos=seq.numel();seq=torch.cat((seq,expected));y=script(script.singleton(expected),k,v,pos)
print("TRANSFORMER_PARITY",nmatch,ntotal,maxerr,flush=True)
assert nmatch==ntotal and maxerr<.02
print("PARAMS",sum(x.numel() for x in s.values()),flush=True)
