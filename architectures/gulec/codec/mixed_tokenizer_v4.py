"""Lossless regrouping of V2 lexical fallback within word/identifier spans.
Preserves native lexical IDs and accepted morphology, never uses original bytes
at decoding. Conservative token crossing or invalid UTF8 runs remain singleton.
"""
import re
from functools import lru_cache
from .mixed_tokenizer import Unit
from .mixed_tokenizer_v2 import MixedTokenizerV2
from .mixed_v4_stream import flatten,parse

class MixedTokenizerV4(MixedTokenizerV2):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self._piece=lru_cache(maxsize=32000)(lambda i:self.lex.decode_ids([i]))
    def manifest(self):
        return {**super().manifest(),"schema":"gulec_mixed_root_control_v4",
                "policy":"V2 exact morphology; within contiguous surface runs group adjacent native lexical pieces wholly within one Unicode word/identifier span (optional leading ASCII space). Crossing spans and invalid UTF8 remain singleton. Bare singleton, START roots [morphs] END for multi-root or morph. No SPELL. No hidden source bytes."}
    def _group_run(self,ids):
        if not ids:return []
        raw=self.lex.decode_ids(ids);pieces=[self._piece(i) for i in ids]
        if b"".join(pieces)!=raw or any(not p for p in pieces):return [Unit((i,)) for i in ids]
        try:s=raw.decode("utf8")
        except UnicodeDecodeError:return [Unit((i,)) for i in ids]
        # Convert character boundaries to byte offsets, including multibyte pieces.
        offs=[0]
        for c in s:offs.append(offs[-1]+len(c.encode("utf8")))
        spans=[(offs[m.start()],offs[m.end()]) for m in re.finditer(r" ?\w+",s)]
        out=[];j=0;p=0;last=None;pending=[]
        def flush():
            if pending:out.append(Unit(tuple(pending)));pending.clear()
        for token,bs in zip(ids,pieces):
            end=p+len(bs)
            while j<len(spans) and spans[j][1]<=p:j+=1
            key=j if j<len(spans) and spans[j][0]<=p and end<=spans[j][1] else None
            if key is None:flush();out.append(Unit((token,)));last=None
            else:
                if key!=last:flush()
                pending.append(token);last=key
            p=end
        flush();assert [i for u in out for i in u.root]==list(ids)
        return out
    def regroup(self,units):
        out=[];run=[]
        for u in units:
            assert not u.spelling
            if not u.morph:run.extend(u.root);continue
            out.extend(self._group_run(run));run=[];out.append(u)
        out.extend(self._group_run(run));return tuple(out)
    def encode_batch(self,docs):return [self.regroup(u) for u in super().encode_batch(docs)]
    def flatten(self,units):
        if any(u.spelling for u in units):raise ValueError("no SPELL")
        return flatten([(u.root,u.morph) for u in units])
    def parse(self,ids):return tuple(Unit(r,m) for r,m in parse(ids))
    def stats(self,units):
        return {**super().stats(units),
                "control_slots":2*sum(bool(u.morph) or len(u.root)>1 for u in units),
                "surface_multi_units":sum(not u.morph and len(u.root)>1 for u in units),
                "surface_multi_root_slots":sum(len(u.root) for u in units if not u.morph and len(u.root)>1)}
