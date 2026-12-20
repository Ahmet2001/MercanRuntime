#!/usr/bin/env python3
"""Offline native codec assets; no Python dependency at runtime."""
import sys,json,hashlib,unicodedata
from pathlib import Path
from nedotokenizer import SurfaceTokenizer
tokroot,morph,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True)
vocab=(tokroot/"assets/surface-vocab.bin").read_bytes();lex=SurfaceTokenizer(vocab,contextual_disambiguation=False)
assert lex.vocabulary_size()==32000
with (out/"pieces.tsv").open("w") as f:
 for i in range(32000):f.write(str(i)+"\t"+lex.decode_ids([i]).hex()+"\n")
m=json.loads(morph.read_text())
assert len(m["expansions"])==337
with (out/"morph.tsv").open("w") as f:
 for t in m["atomic_tags"]:f.write("T\t"+t+"\n")
 for i,r in enumerate(m["rules"]):f.write("R\t"+"\t".join(map(str,r))+"\n")
 for a in m["expansions"]:f.write("E\t"+"\t".join(map(str,a))+"\n")
# Match Python str.isalpha and re \w exactly for the installed Unicode version.
def ranges(pred):
 start=None
 for cp in range(0x110000):
  yes=pred(chr(cp))
  if yes and start is None:start=cp
  if not yes and start is not None:yield start,cp-1;start=None
 if start is not None:yield start,0x10ffff
with (out/"unicode.tsv").open("w") as f:
 for kind,pred in [("A",str.isalpha),("W",lambda c:c.isalnum() or c=="_")]:
  for a,b in ranges(pred):f.write(f"{kind}\t{a}\t{b}\n")
(out/"surface-vocab.bin").write_bytes(vocab)
(out/"manifest.json").write_text(json.dumps({"surface_sha256":hashlib.sha256(vocab).hexdigest(),"morph_sha256":hashlib.sha256(morph.read_bytes()).hexdigest(),"unicode_version":unicodedata.unidata_version},indent=2))
