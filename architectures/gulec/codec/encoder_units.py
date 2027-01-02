"""Encoder V4 input normalization from the aligned training-data contract.

Preserve raw wire lexical IDs. Split surface programs at an internal token
with a unique space-prefixed/bare pair; never silently split morphology.
This is distinct from the decoder's compact whitespace factorization.
"""
from collections import defaultdict

POLICY="v4_unique_space_pair_split_v1"

def paired_space_ids(pieces):
    if len(pieces)!=32000:
        raise ValueError("Expected the exact 32000-piece lexical table")
    by=defaultdict(list)
    for i in range(3,len(pieces)):
        by[pieces[i]].append(i)
    spaced=set()
    for raw,ids in by.items():
        if not raw or raw[:1] in b" \t\r\n\v\f" or len(ids)!=1:
            continue
        other=by.get(b" "+raw,())
        if len(other)==1:
            spaced.add(other[0])
    return frozenset(spaced)

def normalize_encoder_units(units,spaced):
    out=[]
    for roots,morphs in units:
        roots=tuple(roots);morphs=tuple(morphs)
        if not roots:
            raise ValueError("Empty root")
        cuts=[i for i in range(1,len(roots)) if roots[i] in spaced]
        if cuts and morphs:
            raise ValueError("Invalid morphological stem: internal paired space")
        if not cuts:
            out.append((roots,morphs))
        else:
            bounds=[0,*cuts,len(roots)]
            out.extend((roots[a:b],()) for a,b in zip(bounds,bounds[1:]))
    return out
