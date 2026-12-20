"""V2: deterministic Zemberek generation, exact byte gate, lexical fallback.
The source bytes are never available to the decoder. V1 is an immutable dependency
within this version. Same lexical/morph IDs, new framing, no SPELL payload.
"""
from collections import OrderedDict,Counter
from dataclasses import dataclass
import base64,subprocess
from pathlib import Path
from .mixed_tokenizer import MixedTokenizer,Unit,LEX,digest_bytes

SCHEMA="gulec_mixed_realizer_v2"

class RealizationError(ValueError):pass

class WordRealizer:
    def __init__(self,java,dependency_root,classes,timeout=300,max_cache=32768):
        self.java=str(java);self.classpath=str(classes)+":"+str(Path(dependency_root)/"third_party/zemberek-nlp-0.21.0/dependencies/*")
        if not (Path(classes)/"MixedWordRealizer.class").is_file():raise RuntimeError("compile MixedWordRealizer.java first")
        self.timeout=timeout;self.max_cache=max_cache;self.cache=OrderedDict()
        self.requests=0;self.cache_hits=0;self.java_batches=0
    def resolve(self,keys):
        keys=list(dict.fromkeys(keys));out={};missing=[]
        for k in keys:
            self.requests+=1
            if k in self.cache:
                self.cache_hits+=1;self.cache.move_to_end(k);out[k]=self.cache[k]
            else:missing.append(k)
        if missing:
            self.java_batches+=1
            lines=[]
            for i,(stem,tags) in enumerate(missing):
                lines.append("\t".join(("R",str(i),base64.b64encode(stem).decode("ascii"),*tags)))
            p=subprocess.run([self.java,"-Dfile.encoding=UTF-8","-Xmx6g","-cp",self.classpath,"MixedWordRealizer"],
                input="\n".join(lines)+"\n",text=True,encoding="utf8",capture_output=True,timeout=self.timeout,check=True)
            seen=set()
            for line in p.stdout.splitlines():
                if not line.startswith("R2\t"):continue
                f=line.split("\t");assert len(f)==4
                i,n=int(f[1]),int(f[2]);assert 0<=i<len(missing) and i not in seen and n>=0
                seen.add(i);k=missing[i]
                value=(n,base64.b64decode(f[3],validate=True) if n==1 else None)
                assert (value[1] is not None)==(n==1)
                out[k]=value;self.cache[k]=value
                while len(self.cache)>self.max_cache:self.cache.popitem(last=False)
            assert len(seen)==len(missing),"incomplete realizer response"
        return out

class MixedTokenizerV2:
    def __init__(self,vocabulary,morph_vocab,*,root,classes,java=None):
        self.v1=MixedTokenizer(vocabulary,morph_vocab,root=root,java=java)
        self.lex=self.v1.lex;self.tags=self.v1.tags;self.exp=self.v1.exp
        self.start=self.v1.spell;self.end=self.v1.end;self.size=self.v1.size
        self.realizer=WordRealizer(self.v1.java.java,root,classes)
        self.last_routing={}
    def manifest(self):
        m=self.v1.manifest();m.pop("spell_id")
        m.update(schema=SCHEMA,morph_start_id=self.start,realizer_source_sha256=digest_bytes(Path(__file__).with_name("MixedWordRealizer.java").read_bytes()),
            policy="V1 morphology candidates; exact unique WordGenerator surface for full post-root chain and exact observed stem, preserve optional leading ASCII space. Otherwise lexical BPE. No SPELL. Unframed singleton lexical units; MORPH_START + root IDs + morph IDs + END for morphological units. V1 streams incompatible.")
        return m
    def key(self,u):
        raw=self.lex.decode_ids(list(u.root))
        prefix=b" " if raw.startswith(b" ") else b""
        stem=raw[len(prefix):]
        tags=tuple(self.tags[i] for m in u.morph for i in self.exp[m])
        # No whitespace, empty/opaque stems, or huge chains supplied to Java.
        if not stem or not tags or len(tags)>64:return prefix,None
        try:s=stem.decode("utf8")
        except UnicodeDecodeError:return prefix,None
        if not s.isalpha():return prefix,None
        return prefix,(stem,tags)
    def encode_from_v1(self,docs):
        requests={}
        for units in docs:
            for u in units:
                if u.morph:requests[u]=self.key(u)
        resolved=self.realizer.resolve(k for _,k in requests.values() if k is not None)
        routing=Counter();decisions={};fallback=[]
        for u,(prefix,k) in requests.items():
            expected=self.lex.decode_ids(list(u.root+u.spelling))
            n,surface=resolved[k] if k is not None else (0,None)
            # A unique generator result is insufficient: compare full bytes.
            if n==1 and prefix+surface==expected:
                decisions[u]=(Unit(u.root,u.morph),);routing["unique_accepted_types"]+=1
            else:
                reason="ambiguous" if n>1 else ("mismatch" if n==1 else "no_result")
                decisions[u]=(reason,expected);fallback.append(expected);routing[reason+"_types"]+=1
        unique=list(dict.fromkeys(fallback))
        encoded=self.lex.encode_ids_batch(unique,threads=1) if unique else []
        fall={r:tuple(Unit((i,)) for i in ids) for r,ids in zip(unique,encoded)}
        assert len(fall)==len(unique)
        out=[]
        for units in docs:
            row=[]
            for u in units:
                if not u.morph:row.append(u);continue
                d=decisions[u]
                if isinstance(d[0],Unit):
                    routing["accepted_occurrences"]+=1;row.extend(d)
                else:
                    routing[d[0]+"_occurrences"]+=1;row.extend(fall[d[1]])
            out.append(tuple(row))
        self.last_routing=dict(routing);return out
    def encode_batch(self,docs):return self.encode_from_v1(self.v1.encode_batch(docs))
    def encode(self,raw):return self.encode_batch([raw])[0]
    def flatten(self,units):
        out=[]
        for u in units:
            if u.spelling or not u.root or any(not 3<=i<LEX for i in u.root):raise ValueError("invalid root/spelling")
            if any(not 0<=i<len(self.exp) for i in u.morph):raise ValueError("invalid morph")
            if not u.morph:
                if len(u.root)!=1:raise ValueError("surface unit must be singleton")
                out.append(u.root[0])
            else:out.extend((self.start,*u.root,*(LEX+i for i in u.morph),self.end))
        return tuple(out)
    def parse(self,ids):
        out=[];root=[];morph=[];active=False
        for i in ids:
            if type(i) is not int:raise ValueError("integer IDs required")
            if not active:
                if i==self.start:active=True
                elif 3<=i<LEX:out.append(Unit((i,)))
                else:raise ValueError("invalid global token")
            elif i==self.end:
                if not root or not morph:raise ValueError("incomplete morphology")
                out.append(Unit(tuple(root),tuple(morph)));root=[];morph=[];active=False
            elif 3<=i<LEX and not morph:root.append(i)
            elif LEX<=i<self.start and root:morph.append(i-LEX)
            else:raise ValueError("invalid morph program")
        if active:raise ValueError("unterminated morphology")
        return tuple(out)
    def decode_batch(self,streams):
        docs=[self.parse(s) for s in streams]
        requests={u:self.key(u) for units in docs for u in units if u.morph}
        resolved=self.realizer.resolve(k for _,k in requests.values() if k is not None)
        out=[]
        for units in docs:
            parts=[];lex=[]
            for u in units:
                if not u.morph:lex.extend(u.root);continue
                if lex:parts.append(self.lex.decode_ids(lex));lex=[]
                prefix,k=requests[u];n,surface=resolved[k] if k is not None else (0,None)
                if n!=1:raise RealizationError("invalid or ambiguous generated morphology; reject/resample or generate lexical instead")
                parts.append(prefix+surface)
            if lex:parts.append(self.lex.decode_ids(lex))
            out.append(b"".join(parts))
        return out
    def decode(self,stream):return self.decode_batch([stream])[0]
    def stats(self,units):
        return {"global_positions":len(units),"morph_units":sum(bool(u.morph) for u in units),
            "surface_units":sum(not u.morph for u in units),"root_slots":sum(len(u.root) for u in units),
            "morph_slots":sum(len(u.morph) for u in units),"spelling_slots":0,
            "control_slots":2*sum(bool(u.morph) for u in units),"unified_slots":len(self.flatten(units))}
