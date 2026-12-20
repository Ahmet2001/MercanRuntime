import json, sys, time
from pathlib import Path
from codec.mixed_tokenizer_v4 import MixedTokenizerV4
g,morph,classes,orig,out=map(Path,sys.argv[1:])
tok=MixedTokenizerV4((g/"assets/surface-vocab.bin").read_bytes(),morph,root=g,classes=classes)
docs=[bytes.fromhex(l.split("\t")[0]) for l in orig.read_text().splitlines()]
subjects=["Öğrencilerimiz", "Çocuklar", "Öğretmenler", "İstanbul'daki araştırmacılar", "Kedilerimiz", "Mühendisler", "Komşularımız", "Bilim insanları","Türkiye'deki belediyeler","Arkadaşlarımız","Yazarlar","Doktorlar"]
preds=["evlerimizden ayrıldılar.", "yapabileceklerimizi düşündüler.", "geleceklerinden bahsettiler.", "kütüphanedeki kitapları okuyorlar.", "çalışmalarının sonuçlarını paylaştılar.", "bugünkü etkinliğe katılmadılar.", "birbirlerine yardım ediyorlardı.", "yağmur yağınca evlerine döndüler.", "düşüncelerini açıklamışlardı.", "sorularımızı cevaplayabilecekler.", "yeni yöntemler deniyorlar.", "bilgilerimizi değerlendirecekler."]
docs += [(s+" "+v).encode() for s in subjects for v in preds]
words=["evlerimizden","kitaplarımızdaki","görebilecekleriniz","yapamayacaklarımızdan","çalıştırılabilecek","İstanbul’da","Türkiye'nin","ÖĞRENCİLERİMİZ","küçücük","ağacın","rengini","değiştiremedik","şehrimizde","yapmışsınız","bilgisayarlarımız","yazılım","başarılarımızdan","gördüğümüz","yürüyeceğimiz","gülümseyerek"]
formats=["{}"," {}!","{}\n{}","({}) — Türkçe/English 42 🙂","{}\t\tve test_123.","{}: 中文 Ελληνικά"]
for w in words:
 for f in formats:
  docs.append(f.format(w,w).encode())
docs += [x.encode() for x in ["e\u0301 ve I\u0307, İ, ı.", "Bir\u00a0gün\u202fsonra.", "🙂🚀 Türkçe", "a\u200db ve x\u200cy", "123,45 TL; 2026-12-20.", "def test():\n    return 42", "Önce\r\nsonra", "İstanbul’un İstanbul'un", " \t\r\n"]]
docs += [(" ".join(subjects[:4])+" "+v+"\n").encode()*n for v in preds[:3] for n in (4,16,64)]
docs=list(dict.fromkeys(docs))
start=time.perf_counter(); rows=tok.encode_batch(docs)
lex=tok.lex.encode_ids_batch(docs,threads=1)
print("REFERENCE_BATCH_MS",1000*(time.perf_counter()-start), "CASES",len(docs),flush=True)
with (out/"parity.tsv").open("w") as f:
 for raw,u,t in zip(docs,rows,lex):
  f.write(raw.hex()+"\t"+" ".join(map(str,tok.flatten(u)))+"\t"+" ".join(map(str,t))+"\n")
