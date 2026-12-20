"""Lossless mixed-granularity prototype, version-local, no hidden raw sidecar.
Model program: lexical root IDs, optional morph IDs, optional SPELL + lexical
suffix IDs, END. Surface-only units each use a single native lexical ID.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib,json
from pathlib import Path
from nedotokenizer import SurfaceTokenizer,GulecZemberekTokenizer
from .morph_bpe import encode,expansions

SCHEMA="gulec_mixed_lossless_v1"
LEX=32000

def digest_bytes(raw):return hashlib.sha256(raw).hexdigest()

@dataclass(frozen=True)
class Unit:
    root:tuple
    morph:tuple=()
    spelling:tuple=()

class ScanReuseBridge(GulecZemberekTokenizer):
    """Use upstream safe subprocess.run transport, reuse inspector spans per call."""
    def _scan(self,raw):
        if hasattr(self,"scans") and raw in self.scans:return self.scans[raw]
        return super()._scan(raw)

class MixedTokenizer:
    def __init__(self,vocabulary,morph_vocab,*,root,java=None):
        self.vocabulary_sha256=digest_bytes(vocabulary)
        self.lex=SurfaceTokenizer(vocabulary,contextual_disambiguation=False)
        assert self.lex.vocabulary_size()==LEX
        self.java=ScanReuseBridge(vocabulary,root=root,java=java)
        if isinstance(morph_vocab,(str,Path)):morph_vocab=json.loads(Path(morph_vocab).read_text())
        self.tags=tuple(morph_vocab["atomic_tags"]);self.tag_index={t:i for i,t in enumerate(self.tags)}
        self.rules=tuple(tuple(r) for r in morph_vocab["rules"])
        self.exp=tuple(expansions(len(self.tags),self.rules))
        assert [list(r) for r in self.exp]==[list(r) for r in morph_vocab["expansions"]]
        self.spell=LEX+len(self.exp);self.end=self.spell+1;self.size=self.end+1
        self.morph_sha256=digest_bytes(json.dumps({"tags":self.tags,"rules":self.rules},sort_keys=True).encode())
        # Cache bounded; morphology selection never cached across contexts.
        self._morph=lru_cache(maxsize=8192)(lambda seq:encode(seq,len(self.tags),self.rules))

    def manifest(self):
        return {"schema":SCHEMA,"lexical_vocab":LEX,"morph_vocab":len(self.exp),
                "spell_id":self.spell,"end_id":self.end,"unified_vocab":self.size,
                "surface_vocab_sha256":self.vocabulary_sha256,"morph_contract_sha256":self.morph_sha256,
                "zemberek":self.java.zemberek_version,"zemberek_commit":self.java.zemberek_commit,
                "policy":"Morphological Turkish Word, non-runtime, known tags, exact root prefix, nonempty chain. Otherwise single global position per native lexical token. Single ASCII space can prefix morphological root. Spelling suffix is explicit lexical payload, not a sidecar."}

    @staticmethod
    def _utf8(raw):
        try:raw.decode("utf8");return True
        except UnicodeDecodeError:return False

    def _scan(self,raw):
        # Native Rust mode classifier is used for code/opaque routing, never for
        # selected Turkish morphology. Span validation is fail-closed.
        units=self.java._scan(raw);p=0
        for u in units:
            a,b=int(u["start"]),int(u["end"])
            if a!=p or b<=a or raw[a:b]!=u["surface"].encode("utf8"):
                raise ValueError("non-contiguous or inconsistent scanner span")
            p=b
        if p!=len(raw):raise ValueError("incomplete scanner coverage")
        return units

    def _plan(self,raw,units,rows):
        by={(int(r["start"]),int(r["end"])):r for r in rows}
        selected=[];last=0
        for u in units:
            a,b=int(u["start"]),int(u["end"])
            r=by.get((a,b))
            if u["kind"]!="Word" or u.get("mode","").lower()!="turkish" or not r:continue
            if r["status"]!="Morphological" or r["runtime"]:continue
            chain=r["morph_chain"]
            if not chain or any(t not in self.tag_index for t in chain):continue
            root=r["root_surface"].encode("utf8")
            if not root or not raw[a:b].startswith(root):continue
            # No case-fold or phonological guessing. Exact suffix bytes carry
            # all observed spelling variation. One normal space may be attached.
            begin=a
            if a>last and raw[a-1:a]==b" " and (a<2 or raw[a-2:a-1] not in (b" ",b"\t",b"\r",b"\n")):begin=a-1
            if begin>last:selected.append(("surface",raw[last:begin],b"",()))
            root=raw[begin:a]+root
            suf=raw[begin+len(root):b]
            morph=self._morph(tuple(self.tag_index[t] for t in chain))
            selected.append(("morph",root,suf,morph));last=b
        if last<len(raw):selected.append(("surface",raw[last:],b"",()))
        return selected

    def encode_batch(self,documents):
        documents=list(documents)
        if any(not isinstance(x,bytes) for x in documents):raise TypeError("bytes required")
        scans={};candidates=[]
        # Invalid UTF-8 and code-only documents bypass Java completely.
        for raw in dict.fromkeys(documents):
            if not raw or not self._utf8(raw):continue
            scans[raw]=self._scan(raw)
            if any(u["kind"]=="Word" and u.get("mode","").lower()=="turkish" for u in scans[raw]):candidates.append(raw)
        self.java.scans=scans
        try:meta=self.java.gulec_rich_metadata_batch(candidates) if candidates else []
        finally:del self.java.scans
        assert len(meta)==len(candidates)
        rowmap=dict(zip(candidates,meta))
        plans=[self._plan(raw,scans.get(raw,()),rowmap.get(raw,())) for raw in documents]
        parts=list(dict.fromkeys(p for plan in plans for _,a,b,_ in plan for p in (a,b) if p))
        values=self.lex.encode_ids_batch(parts,threads=1) if parts else []
        assert len(values)==len(parts)
        table={b"":()}
        for raw,ids in zip(parts,values):
            ids=tuple(ids)
            if not ids or not all(3<=i<LEX for i in ids):raise ValueError("invalid native content IDs")
            table[raw]=ids
        out=[]
        for plan in plans:
            units=[]
            for kind,root,suffix,morph in plan:
                if kind=="surface":units.extend(Unit((i,)) for i in table[root])
                else:units.append(Unit(table[root],morph,table[suffix]))
            out.append(tuple(units))
        return out

    def encode(self,raw):return self.encode_batch([raw])[0]

    def flatten(self,units):
        out=[]
        for u in units:
            if not u.root or any(not 3<=i<LEX for i in (*u.root,*u.spelling)):raise ValueError("bad lexical payload")
            if any(not 0<=i<len(self.exp) for i in u.morph):raise ValueError("bad morph ID")
            if not u.morph and (u.spelling or len(u.root)!=1):raise ValueError("surface unit must contain exactly one lexical token")
            out.extend(u.root);out.extend(LEX+i for i in u.morph)
            if u.spelling:out.append(self.spell);out.extend(u.spelling)
            out.append(self.end)
        return tuple(out)

    def parse(self,ids):
        out=[];root=[];morph=[];spell=[];phase=0
        for i in ids:
            if type(i) is not int:raise ValueError("integer token IDs required")
            if i==self.end:
                if not root or (phase==2 and not spell):raise ValueError("empty or truncated unit")
                if not morph and len(root)!=1:raise ValueError("surface unit must contain exactly one lexical token")
                out.append(Unit(tuple(root),tuple(morph),tuple(spell)));root=[];morph=[];spell=[];phase=0
            elif i==self.spell:
                if phase!=1 or not morph:raise ValueError("invalid SPELL")
                phase=2
            elif 3<=i<LEX:
                if phase==1:raise ValueError("lexical token after morph without SPELL")
                (spell if phase==2 else root).append(i)
            elif LEX<=i<self.spell:
                if not root or phase==2:raise ValueError("invalid morph placement")
                phase=1;morph.append(i-LEX)
            else:raise ValueError("invalid content token")
        if root or morph or spell or phase:raise ValueError("missing END")
        return tuple(out)

    def decode_units(self,units):
        # No Java, source text, offsets, or external spelling metadata.
        # Decode lexical pieces in one call so partial UTF-8 pieces rejoin exactly.
        ids=[i for u in units for i in (*u.root,*u.spelling)]
        return self.lex.decode_ids(ids)

    def decode(self,stream):return self.decode_units(self.parse(stream))

    def stats(self,units):
        return {"global_positions":len(units),"morph_units":sum(bool(u.morph) for u in units),
                "surface_units":sum(not u.morph for u in units),
                "root_slots":sum(len(u.root) for u in units),
                "morph_slots":sum(len(u.morph) for u in units),
                "spelling_slots":sum(len(u.spelling) for u in units),
                "control_slots":len(units)+sum(bool(u.spelling) for u in units),
                "unified_slots":len(self.flatten(units))}
