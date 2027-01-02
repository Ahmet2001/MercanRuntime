#!/usr/bin/env python3
"""Compare the native .mercan C ABI against the historical trusted reference fixtures."""
import argparse
import ctypes as C
import json
from pathlib import Path

import torch

class Unit(C.Structure):
    _fields_=[("root_count",C.c_uint32),("morph_count",C.c_uint32),
              ("roots",C.c_int32*64),("morphs",C.c_int32*64)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("library",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("fixture_dir",type=Path)
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--all",action="store_true")
    args=p.parse_args()
    lib=C.CDLL(str(args.library.resolve()))
    lib.mercan_gulec_encoder_api_version.restype=C.c_uint32
    lib.mercan_gulec_encoder_last_error.restype=C.c_char_p
    load=lib.mercan_gulec_encoder_load_v1
    load.argtypes=[C.c_char_p,C.c_int32];load.restype=C.c_void_p
    free=lib.mercan_gulec_encoder_free_v1
    free.argtypes=[C.c_void_p];free.restype=None
    size=lib.mercan_gulec_encoder_size_v1
    size.argtypes=[C.c_void_p];size.restype=C.c_uint32
    embed=lib.mercan_gulec_encoder_embed_v1
    embed.argtypes=[C.c_void_p,C.POINTER(Unit),C.c_size_t,C.POINTER(C.c_uint32),C.c_size_t,C.POINTER(C.c_float),C.c_size_t]
    embed.restype=C.c_int32
    assert lib.mercan_gulec_encoder_api_version()==1
    assert not load(b"/definitely-not-a-real-mercan-model",-1)
    m=load(str(args.model).encode(),args.device)
    if not m: raise RuntimeError(lib.mercan_gulec_encoder_last_error().decode())
    try:
        assert size(m)==512
        # Only trusted local fixtures are loaded with TorchScript. Neural
        # inference through the tested C ABI does not execute Python.
        state=dict(torch.jit.load(str(args.fixture_dir/"fixtures.pt"),map_location="cpu").named_buffers())
        meta=json.loads((args.fixture_dir/"meta.json").read_text())
        selected=meta if args.all else [next(x for x in meta if x["docs"]==b) for b in (1,8,32,64,128)]
        worst=0.0
        for row in selected:
            prefix=f'b{row["index"]}_native_'
            def v(name): return state[prefix+name].tolist()
            roots,ro,morphs,mo,inv,cu=[v(k) for k in ("root_ids","root_off","morph_ids","morph_off","lexical_inverse","cu")]
            units=(Unit*len(inv))()
            for i,j in enumerate(inv):
                r=roots[ro[j]:ro[j+1]];s=[x-1 for x in morphs[mo[j]:mo[j+1]]]
                assert len(r)>0 and len(r)+len(s)<=64
                u=units[i];u.root_count=len(r);u.morph_count=len(s)
                for k,x in enumerate(r):u.roots[k]=x
                for k,x in enumerate(s):u.morphs[k]=x
            offsets=(C.c_uint32*len(cu))(*cu)
            docs=len(cu)-1
            out=(C.c_float*(512*docs))()
            if embed(m,units,len(units),offsets,docs,out,len(out))!=0:
                raise RuntimeError(lib.mercan_gulec_encoder_last_error().decode())
            y=torch.tensor(list(out)).reshape(docs,512)
            gold=state[prefix+"gold"]
            error=((y-gold).norm(dim=-1)/gold.norm(dim=-1).clamp_min(1e-12)).max().item()
            worst=max(worst,error)
            print("ENCODER_ABI_PARITY",row["index"],docs,error,flush=True)
            assert torch.isfinite(y).all() and error<0.015
            assert (y.norm(dim=-1)-1).abs().max()<1e-4
            assert embed(m,units,len(units),offsets,docs,out,len(out)-1)==-1
            # A malformed input must fail closed, not produce an embedding.
            saved=units[0].root_count;units[0].root_count=0
            assert embed(m,units,len(units),offsets,docs,out,len(out))==-1
            units[0].root_count=saved
        print("GULEC_ENCODER_ABI_PASS",len(selected),worst,flush=True)
    finally:
        free(m)
if __name__=="__main__":main()
