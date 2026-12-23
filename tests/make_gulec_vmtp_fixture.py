#!/usr/bin/env python3
"""Generate a synthetic, untrained vMTP FP32 fixture. No private checkpoint/tokenizer data."""
import ctypes
import pathlib
import struct
import sys
import math
D, FF, L, LEX, MORPH = 896, 3456, 28, 32000, 337
def s(v):
    b=v.encode("utf-8")
    return struct.pack("<Q",len(b))+b
meta={
    "mercan.format":"mercan","mercan.format_version":1,"mercan.runtime_abi":1,
    "general.architecture":"gulec-vmtp","mercan.model_family":"gulec-vmtp",
    "gulec-vmtp.profile":"experimental.cpu.pretokenized.fp32.v1",
    "mercan.tokenizer.type":"gulec_mixed_root_control_v4",
    "mercan.tokenizer.surface_vocab_sha256":"72412d981dac65a29d1767bc98821fc2bcffc2de53c534e7c719598515bfb600",
    "mercan.tokenizer.morph_contract_sha256":"46a3d84314a0db66c37b848ea3318f63b7608b31e51b681e9da58726b26cd2a1",
    "general.alignment":32,"gulec-vmtp.embedding_length":D,"gulec-vmtp.block_count":L,
    "gulec-vmtp.attention.head_count":14,"gulec-vmtp.feed_forward_length":FF,
    "gulec-vmtp.context_length":4096,"gulec-vmtp.lexical_vocab":LEX,"gulec-vmtp.morph_vocab":MORPH,
}
tensors=[]
def t(name,shape,typ=0,values=None):
    count=math.prod(shape)
    data=None if values is None else struct.pack("<"+("i" if typ==26 else "f")*count,*values)
    tensors.append((name,shape,typ,count*4,data))
def v(name,n,one=False): t(name,(n,),values=[1.0]*n if one else None)
def m(name,r,c): t(name,(r,c))
t("compiler.lexical.weight",(4,D),values=[1.0]*(4*D))
m("compiler.S.emb.weight",MORPH,D)
for name in ("compiler.space_embedding","compiler.C.norm.weight","compiler.T.norm.weight","backbone.norm.weight","decoder.norm.weight"):
    v(name,D,True)
t("compiler.root_sign_masks",(512,D),26,[1]*(512*D))
t("old_to_new",(LEX,),26,[0,1,2]+[3]*(LEX-3))
t("space_flags",(LEX,),26)
t("bare",(4,),26,[0,1,2,3])
t("spaced",(4,),26,[-1]*4)
m("decoder.root_conditioner.down.weight",128,D)
m("decoder.root_conditioner.up.weight",D,128)
for head in ("rc","mc"):
    m("decoder."+head+".linear.weight",3,D)
    v("decoder."+head+".linear.bias",3)
m("decoder.space_head.weight",1,D)
v("decoder.space_head.bias",1)
m("decoder.tail_q.weight",1,D)
m("decoder.tail_w.weight",1,1)
for head,out in (("root",D),("morph",MORPH)):
    prefix="decoder."+head+"."
    m(prefix+"c.weight",1,D)
    m(prefix+"p.weight",1,32)
    m(prefix+"l.weight",1,32)
    m(prefix+"out.weight",out,1)
    v(prefix+"c.bias",1)
    v(prefix+"out.bias",out)
    if head=="morph":v(prefix+"fast_bias",1)
for i in range(L):
    p=f"backbone.blocks.{i}."
    v(p+"n1.weight",D,True);v(p+"n2.weight",D,True)
    m(p+"qkv.weight",3*D,D);m(p+"o.weight",D,D)
    m(p+"ff.0.weight",FF,D);m(p+"ff.2.weight",D,FF)
    v(p+"ff.0.bias",FF);v(p+"ff.2.bias",D)
header=bytearray(b"GGUF"+struct.pack("<IQQ",3,len(tensors),len(meta)))
for key,val in meta.items():
    header+=s(key)
    header+=struct.pack("<I",8)+s(val) if isinstance(val,str) else struct.pack("<II",4,val)
offset=0;entries=[]
for name,shape,typ,nbytes,data in tensors:
    offset=(offset+31)&~31
    header+=s(name)+struct.pack("<I",len(shape))+struct.pack("<"+"Q"*len(shape),*reversed(shape))+struct.pack("<IQ",typ,offset)
    entries.append((offset,data));offset+=nbytes
header+=bytes((-len(header))%32)
path=pathlib.Path(sys.argv[1]);path.parent.mkdir(parents=True,exist_ok=True)
with path.open("wb") as f:
    if sys.platform=="win32":
        import msvcrt
        from ctypes import wintypes
        api=ctypes.WinDLL("kernel32",use_last_error=True)
        api.DeviceIoControl.argtypes=[wintypes.HANDLE,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD),ctypes.c_void_p]
        api.DeviceIoControl.restype=wintypes.BOOL
        returned=wintypes.DWORD()
        api.DeviceIoControl(msvcrt.get_osfhandle(f.fileno()),0x900c4,None,0,None,0,ctypes.byref(returned),None)
    f.write(header)
    f.truncate(len(header)+offset)
    for off,data in entries:
        if data is not None:
            f.seek(len(header)+off)
            f.write(data)
print("SYNTHETIC_VMTP_FIXTURE",path.stat().st_size,"bytes",flush=True)
