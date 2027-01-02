"""Compare independent CPU BLAS inference against FP32 Transformers.
Use representative historical structured fixtures; no BF16/CUDA reference
substitution. This script uses Torch for tests only, not CPU runtime.
"""
import argparse, ctypes as C, json, time
from pathlib import Path
import torch
from transformers import AutoModel
from gulec import collate_units
class Unit(C.Structure):
    _fields_=[("root_count",C.c_uint32),("morph_count",C.c_uint32),
              ("roots",C.c_int32*64),("morphs",C.c_int32*64)]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("library","model","hf","fixtures"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    lib=C.CDLL(str(a.library.resolve()))
    def bind(name,rt,*args):
        fn=getattr(lib,name);fn.restype=rt;fn.argtypes=args;return fn
    error=bind("mercan_gulec_encoder_last_error",C.c_char_p)
    load=bind("mercan_gulec_encoder_load_v1",C.c_void_p,C.c_char_p,C.c_int32)
    free=bind("mercan_gulec_encoder_free_v1",None,C.c_void_p)
    embed=bind("mercan_gulec_encoder_embed_v1",C.c_int32,C.c_void_p,C.POINTER(Unit),C.c_size_t,C.POINTER(C.c_uint32),C.c_size_t,C.POINTER(C.c_float),C.c_size_t)
    assert not load(str(a.model).encode(),0),"CPU library accepted GPU index"
    m=load(str(a.model).encode(),-1)
    assert m,error()
    hf=AutoModel.from_pretrained(a.hf,trust_remote_code=True,local_files_only=True).eval()
    fixture=dict(torch.jit.load(str(a.fixtures/"fixtures.pt"),map_location="cpu").named_buffers())
    meta=json.loads((a.fixtures/"meta.json").read_text())
    worst=0.;total=0
    try:
        # First document of every group, and full batch for the shortest group.
        for row in meta:
            prefix=f'b{row["index"]}_native_'
            def v(k):return fixture[prefix+k].tolist()
            roots,ro,morphs,mo,inv,cu=map(v,("root_ids","root_off","morph_ids","morph_off","lexical_inverse","cu"))
            units=[(roots[ro[j]:ro[j+1]],[x-1 for x in morphs[mo[j]:mo[j+1]]]) for j in inv]
            docs=[units[x:y] for x,y in zip(cu,cu[1:])][:1 if row["index"]!=32 else 8]
            packed=[];offsets=[0]
            for d in docs:
                for r,mo_ in d:
                    u=Unit(len(r),len(mo_))
                    for i,x in enumerate(r):u.roots[i]=x
                    for i,x in enumerate(mo_):u.morphs[i]=x
                    packed.append(u)
                offsets.append(len(packed))
            inp=(Unit*len(packed))(*packed);off=(C.c_uint32*len(offsets))(*offsets)
            out=(C.c_float*(512*len(docs)))()
            t=time.monotonic();rc=embed(m,inp,len(inp),off,len(docs),out,len(out));elapsed=time.monotonic()-t
            assert rc==0,error()
            y=torch.tensor(list(out)).reshape(len(docs),512)
            with torch.inference_mode():gold=hf(**collate_units(docs)).pooler_output
            err=((y-gold).norm(dim=-1)/gold.norm(dim=-1).clamp_min(1e-12)).max().item()
            assert torch.isfinite(y).all() and err<.001,(row["index"],err)
            assert embed(m,inp,len(inp),off,len(docs),out,len(out)-1)!=0
            worst=max(worst,err);total+=len(docs)
            print("CPU_PARITY",row["index"],len(docs),len(inp),err,elapsed,flush=True)
        print("CPU_ENCODER_PASS",len(meta),total,worst,flush=True)
    finally:free(m)
if __name__=="__main__":main()
