#!/usr/bin/env python3
"""Lossless V4 tokenizer and strict persistent Zemberek morphology realization over local UDS.
Transport: ENC <hex> -> OK <ids>; DEC <ids> -> OK <hex>/INVALID; COUNT <hex> -> OK <n>.
"""
import argparse,base64,collections,json,os,socket,subprocess,traceback
from pathlib import Path
from codec.mixed_tokenizer_v4 import MixedTokenizerV4
from codec.mixed_tokenizer import Unit
from codec.encoder_units import POLICY, paired_space_ids, normalize_encoder_units

class Realizer:
    def __init__(self,root,morph,classes):
        self.tok=MixedTokenizerV4((root/"assets/surface-vocab.bin").read_bytes(),morph,root=root,classes=classes)
        r=self.tok.realizer
        self.proc=subprocess.Popen([r.java,"-Dfile.encoding=UTF-8","-Xmx6g","-cp",r.classpath,"MixedWordRealizer"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf8",bufsize=1)
        self.cache=collections.OrderedDict();self.seq=0
        self.encoder_spaces=None
    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
    def decode(self,ids):
        units=self.tok.parse(ids)
        if len(units)!=1:raise ValueError("expected exactly one unit")
        u=units[0]
        if not u.morph:return self.tok.lex.decode_ids(list(u.root))
        prefix,key=self.tok.key(u)
        if key is None:return None
        if key in self.cache:
            self.cache.move_to_end(key);n,raw=self.cache[key]
        else:
            self.seq+=1
            stem,tags=key
            self.proc.stdin.write("\t".join(("R",str(self.seq),base64.b64encode(stem).decode(),*tags))+"\n");self.proc.stdin.flush()
            while True:
                line=self.proc.stdout.readline()
                if not line:raise RuntimeError("Java realizer closed")
                if line.startswith("R2\t"):break
            _,i,n,payload=line.rstrip("\n").split("\t")
            if int(i)!=self.seq:raise RuntimeError("realizer sequence")
            n=int(n);raw=base64.b64decode(payload,validate=True) if n==1 else None
            self.cache[key]=n,raw
            if len(self.cache)>8192:self.cache.popitem(last=False)
        return prefix+raw if n==1 else None
    def encode(self,raw):
        ids=self.tok.flatten(self.tok.encode(raw))
        # The original prompt must round trip exactly.
        if self.tok.decode(ids)!=raw:raise RuntimeError("prompt round-trip failed")
        return ids
    def encode_encoder(self,raw):
        if self.encoder_spaces is None:
            self.encoder_spaces=paired_space_ids([self.tok.lex.decode_ids([i]) if i>=3 else b"" for i in range(32000)])
        original=self.tok.parse(self.encode(raw))
        units=normalize_encoder_units([(u.root,u.morph) for u in original],self.encoder_spaces)
        ids=self.tok.flatten(tuple(Unit(r,m) for r,m in units))
        if self.tok.decode(ids)!=raw:raise RuntimeError("encoder normalization round-trip failed")
        return ids
    def request(self,line):
        op,_,value=line.partition(" ")
        if op=="ENCODER_MANIFEST":return "OK "+json.dumps({**self.tok.manifest(),"encoder_unit_policy":POLICY},sort_keys=True,separators=(",",":"))
        if op=="ENCODER_ENC":return "OK "+" ".join(map(str,self.encode_encoder(bytes.fromhex(value))))
        if op=="ENC":return "OK "+" ".join(map(str,self.encode(bytes.fromhex(value))))
        if op=="DEC":
            r=self.decode([int(i) for i in value.split()])
            return "INVALID" if r is None else "OK "+r.hex()
        if op=="COUNT":return "OK "+str(len(self.tok.lex.encode_ids(bytes.fromhex(value))))
        if op=="PING":return "OK ready"
        raise ValueError("unknown op")
def main():
    p=argparse.ArgumentParser()
    for k in ("socket","tokenizer","morph","classes"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=Realizer(a.tokenizer,a.morph,a.classes)
    try:
        assert r.decode([32337,396,32174,32006,32338])=="evlerimizden".encode()
        r.cache.clear()
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
            s.bind(str(a.socket));os.chmod(a.socket,0o600);s.listen(4)
            print("CODEC_READY",flush=True)
            while True:
                conn,_=s.accept()
                with conn,conn.makefile("rwb") as f:
                    for line in f:
                        try:reply=r.request(line.decode("ascii").rstrip("\n"))
                        except Exception as e:
                            traceback.print_exc();reply="ERR "+type(e).__name__
                        f.write((reply+"\n").encode());f.flush()
    finally:r.close();a.socket.unlink(missing_ok=True)
if __name__=="__main__":main()
