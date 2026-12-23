#!/usr/bin/env python3
"""Real FP32 checkpoint parity and bounds tests for the isolated CPU vMTP API."""
import ctypes as C,json,math,sys,time
from pathlib import Path
lib=C.CDLL(sys.argv[1]);root=Path(sys.argv[2]);V=C.c_void_p;I=C.c_int32;U=C.c_uint32
class Unit(C.Structure):
    _fields_=[("root_count",U),("morph_count",U),("roots",I*64),("morphs",I*64)]
def bind(n,args,result):
    f=getattr(lib,"mercan_gulec_vmtp_"+n);f.argtypes=args;f.restype=result;return f
error=bind("last_error",[],C.c_char_p)
load=bind("load",[C.c_char_p],V);free=bind("free",[V],None)
create=bind("context_create",[V,U,C.c_uint64],V);destroy=bind("context_free",[V],None)
reset=bind("reset",[V,C.c_uint64],I);position=bind("position",[V],U)
decode=bind("decode_unit",[V,C.POINTER(Unit)],I)
predict=bind("predict",[V,C.c_float,U,C.POINTER(Unit)],I)
hidden=bind("hidden",[V,C.POINTER(C.c_float),C.c_size_t],I)
def check(v):assert v==0,error()
def unit(roots,morphs):
    x=Unit();x.root_count=len(roots);x.morph_count=len(morphs)
    x.roots[:len(roots)]=roots;x.morphs[:len(morphs)]=morphs;return x
def ids(u):return list(u.roots[:u.root_count]),list(u.morphs[:u.morph_count])
assert not load(b"/nonexistent/vmtp.mercan")
m=load(str(root/"model.mercan").encode());assert m,error()
assert not create(m,0,1)
c=create(m,8,42);assert c,error()
free(m) # context retains mapping
try:
    out=Unit();buf=(C.c_float*896)()
    assert predict(c,0,40,C.byref(out))==-1
    bad=unit([32000],[]);assert decode(c,C.byref(bad))==-1 and position(c)==0
    ref=json.loads((root/"cpu_reference.json").read_text());start=time.monotonic()
    for i,row in enumerate(ref):
        u=unit(row["input_roots"],row["input_morphs"])
        check(decode(c,C.byref(u)));assert position(c)==i+1
        check(hidden(c,buf,896));check(predict(c,0,40,C.byref(out)))
        rel=math.sqrt(sum((a-b)**2 for a,b in zip(buf,row["hidden"]))/sum(b*b for b in row["hidden"]))
        assert rel<0.001,(i,rel)
        assert ids(out)==(row["roots"],row["morphs"]),(i,ids(out),row["roots"],row["morphs"])
        print("PARITY",i,"relative_l2",rel,"roots",ids(out)[0],"morphs",ids(out)[1],flush=True)
    print("FIVE_STEPS_SECONDS",time.monotonic()-start,flush=True)
    check(reset(c,42));assert position(c)==0
    u=unit(ref[0]["input_roots"],ref[0]["input_morphs"]);check(decode(c,C.byref(u)))
    check(predict(c,.8,40,C.byref(out)));first=ids(out)
    check(reset(c,42));check(decode(c,C.byref(u)));check(predict(c,.8,40,C.byref(out)));assert first==ids(out)
    bad=unit([1],[337]);assert decode(c,C.byref(bad))==-1 and position(c)==1
    print("VMTP_CPU_PARITY_PASS 5/5; RESET, OWNERSHIP, SAMPLING AND INVALID IDS PASS",flush=True)
finally:destroy(c)
