import sys,json
from pathlib import Path
from codec.mixed_tokenizer_v4 import MixedTokenizerV4
g,morph,classes,prompts,old,out=map(Path,sys.argv[1:])
tok=MixedTokenizerV4((g/"assets/surface-vocab.bin").read_bytes(),morph,root=g,classes=classes)
docs=[q["text"].encode() for q in json.loads(prompts.read_text())]
docs += [x.encode() for x in ["evlerimizden çıktık."," İstanbul'da yağmur yağıyor.  Kedilerimiz koşuyor.","Bugün\nTürkiye’de bilim ve teknoloji!","def f(x):\n    return x+1 # hello","     \t\r\n","Türkçe, English, 中文, 42, 🙂.","Ben onun kitaplarını okuyordum.","İşçilerden, öğretmenlerden, öğrencilerimizden."," a b  c\tğ","ÖĞRETMENLERİMİZ, evlerimizden.",""]]
docs += [b"\xff\x00\xc0 abc"]
rows=tok.encode_batch(docs);lex=tok.lex.encode_ids_batch(docs,threads=1)
with (out/"parity.tsv").open("w") as f:
 for raw,u,t in zip(docs,rows,lex):f.write(raw.hex()+"\t"+" ".join(map(str,tok.flatten(u)))+"\t"+" ".join(map(str,t))+"\n")
with (out/"trace.tsv").open("w") as f:
 for l in old.read_text().splitlines():
  if l.startswith("TRIAL\t"):
   q=l.split("\t");f.write(q[15]+"\t"+q[16]+"\n")
print("REFERENCE_READY",len(docs),flush=True)
