#!/usr/bin/env python3
"""Convert a signed T-free encoder safetensors release or trusted historical pack to .mercan."""
import argparse
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

import torch

SURFACE = "72412d981dac65a29d1767bc98821fc2bcffc2de53c534e7c719598515bfb600"
MORPH = "46a3d84314a0db66c37b848ea3318f63b7608b31e51b681e9da58726b26cd2a1"
D, L, H, FF = 512, 10, 8, 2048
SHAPES = {
    "lex_emb_weight": (32001, D),
    "lex_cst_morph_weight": (338, D),
    "lex_cst_root_norm_weight": (D,),
    "lex_cst_out_norm_weight": (D,),
    "lex_cst_sign_masks": (64, D),
    "backbone_norm_weight": (D,),
}
for j in range(L):
    p = f"backbone_layers_{j}_"
    SHAPES.update({p+"n1_weight":(D,), p+"n2_weight":(D,), p+"qkv_weight":(3*D,D),
                   p+"o_weight":(D,D), p+"ff1_weight":(FF,D), p+"ff2_weight":(D,FF)})

def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib,"file_digest") else _sha(f)

def _sha(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1024*1024), b""):
        h.update(b)
    return h.hexdigest()

def string(value):
    b = value.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

def align(n):
    return (n+31)&~31

def export(pack, manifest, output):
    raw = manifest.read_bytes()
    obj = json.loads(raw)
    tok = obj.get("tokenizer", obj)
    expected = {"schema":"gulec_mixed_root_control_v4", "lexical_vocab":32000,
                "morph_vocab":337, "zemberek":"0.21.0",
                "surface_vocab_sha256":SURFACE, "morph_contract_sha256":MORPH}
    if any(tok.get(k)!=v for k,v in expected.items()):
        raise ValueError("Tokenization manifest does not match the pinned encoder profile")
    # Only run this on a trusted local research pack. Output contains no executable code.
    if pack.suffix == ".safetensors":
        from safetensors.torch import load_file
        config=json.loads(pack.with_name("config.json").read_text())
        required={"model_type":"gulec_encoder_v4","profile":"signed_tfree_v4","hidden_size":D,
                  "num_hidden_layers":L,"num_attention_heads":H,"intermediate_size":FF,
                  "lexical_vocab_size":32000,"morph_vocab_size":337,"max_slots":64,
                  "rope_theta":10000.0}
        if any(config.get(k)!=v for k,v in required.items()):
            raise ValueError("Unsupported encoder configuration")
        if tok.get("encoder_unit_policy")!="v4_unique_space_pair_split_v1":
            raise ValueError("Missing encoder unit normalization policy")
        raw_state=load_file(str(pack),device="cpu")
        state={k.replace(".","_"):v for k,v in raw_state.items()}
        if len(raw_state)!=len(state) or set(state)!=set(SHAPES):
            raise ValueError("Unexpected release tensor keys")
    else:
        state = dict(torch.jit.load(str(pack), map_location="cpu").named_buffers())
    tensors=[]
    for name, shape in SHAPES.items():
        t=state[name].detach().cpu().contiguous()
        if tuple(t.shape)!=shape:
            raise ValueError(f"{name}: unsupported tensor shape {tuple(t.shape)}")
        if name=="lex_cst_sign_masks":
            if not bool(((t==1)|(t==-1)).all()): raise ValueError("invalid sign masks")
            a=t.to(torch.int32).numpy().astype("<i4",copy=False); typ=26
        else:
            if t.dtype!=torch.float32 or not bool(torch.isfinite(t).all()):
                raise ValueError(f"{name}: expected finite FP32 weights")
            a=t.numpy().astype("<f4",copy=False); typ=0
        tensors.append((name,shape,typ,a))
    meta={
        "mercan.format":"mercan","mercan.format_version":1,"mercan.runtime_abi":1,
        "general.architecture":"gulec-encoder","mercan.model_family":"gulec-encoder",
        "general.alignment":32,"gulec-encoder.profile":"experimental.cuda.pretokenized.bf16.v1",
        "gulec-encoder.embedding_length":D,"gulec-encoder.block_count":L,
        "gulec-encoder.attention.head_count":H,"gulec-encoder.feed_forward_length":FF,
        "gulec-encoder.lexical_vocab":32000,"gulec-encoder.morph_vocab":337,
        "mercan.tokenizer.type":"gulec_mixed_root_control_v4",
        "mercan.tokenizer.surface_vocab_sha256":SURFACE,"mercan.tokenizer.morph_contract_sha256":MORPH,
        "gulec-encoder.source_pack_sha256":sha_file(pack),
        "gulec-encoder.source_manifest_sha256":hashlib.sha256(raw).hexdigest(),
    }
    header=bytearray(b"GGUF"+struct.pack("<IQQ",3,len(tensors),len(meta)))
    for key,val in meta.items():
        header+=string(key)
        header+=struct.pack("<I",8)+string(val) if isinstance(val,str) else struct.pack("<II",4,val)
    offset=0; entries=[]
    for name,shape,typ,a in tensors:
        offset=align(offset)
        header+=string(name)+struct.pack("<I",len(shape))+struct.pack("<"+"Q"*len(shape),*reversed(shape))+struct.pack("<IQ",typ,offset)
        entries.append((offset,a));offset+=a.nbytes
    header+=bytes((-len(header))%32)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists(): raise FileExistsError(output)
    fd,tmp=tempfile.mkstemp(prefix=output.name+".",dir=output.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(header)
            for off,a in entries:
                f.seek(len(header)+off)
                f.write(memoryview(a).cast("B"))
            f.flush();os.fsync(f.fileno())
        # No silent overwrite, even if another process wrote the destination.
        os.link(tmp,output)
    finally:
        os.unlink(tmp)
    print("GULEC_ENCODER_EXPORT", output.stat().st_size, sha_file(output), flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trusted_pack",type=Path,help="model.safetensors (preferred) or trusted historical TorchScript pack")
    p.add_argument("tokenizer_manifest",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    export(args.trusted_pack,args.tokenizer_manifest,args.output)
