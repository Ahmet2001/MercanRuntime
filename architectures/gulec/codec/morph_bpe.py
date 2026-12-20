"""Deterministic within-word morpheme BPE. Atomic IDs and merge order are versioned."""
from collections import Counter

def merge(seq,pair,token):
    out=[]; i=0
    while i<len(seq):
        if i+1<len(seq) and (seq[i],seq[i+1])==pair:
            out.append(token);i+=2
        else:out.append(seq[i]);i+=1
    return tuple(out)

def fit(chains,atomic,limit=256):
    table=Counter(tuple(x) for x in chains)
    rules=[]
    for i in range(limit):
        pc=Counter()
        for seq,n in table.items():
            for p in zip(seq,seq[1:]):pc[p]+=n
        if not pc:break
        pair=min(pc,key=lambda p:(-pc[p],p))
        if pc[pair]<2:break
        token=atomic+i
        rules.append(pair)
        nxt=Counter()
        for x,n in table.items():nxt[merge(x,pair,token)]+=n
        table=nxt
    return rules

def encode(seq,atomic,rules):
    x=tuple(seq)
    for i,p in enumerate(rules):x=merge(x,tuple(p),atomic+i)
    return x

def expansions(atomic,rules):
    out=[(i,) for i in range(atomic)]
    for pair in rules:
        a,b=pair
        if not(0<=a<len(out) and 0<=b<len(out)):raise ValueError("invalid forward merge")
        out.append(out[a]+out[b])
    return out
