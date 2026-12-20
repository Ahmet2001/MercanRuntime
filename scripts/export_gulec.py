#!/usr/bin/env python3
"""Export the exact 1717933 T-Free encoder (FP32, no optimizer, no pickle runtime)."""
import argparse
from pathlib import Path
import struct
import torch

D, L, H, FF, R, M = 512, 10, 8, 2048, 32001, 338
SCHEMA = "fused_cst_corpus_graph_v1"
VARIANT = "tfree_fused_full"

def layout():
    yield "lex.emb.weight", (R, D)
    yield "lex.cst.morph.weight", (M, D)
    yield "lex.cst.root_norm.weight", (D,)
    yield "lex.cst.out_norm.weight", (D,)
    yield "lex.cst.sign_masks", (64, D)
    for i in range(L):
        p = f"backbone.layers.{i}."
        for name, shape in (("n1.weight", (D,)), ("n2.weight", (D,)),
                            ("qkv.weight", (3*D, D)), ("o.weight", (D,D)),
                            ("ff1.weight", (FF,D)), ("ff2.weight", (D,FF))):
            yield p+name, shape
    yield "backbone.norm.weight", (D,)

def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != SCHEMA or checkpoint.get("variant") != VARIANT:
        raise ValueError("Expected the T-Free fused corpus-graph checkpoint, not BPE or bypass")
    if checkpoint.get("mode") not in ("graph", "regular"):
        raise ValueError("Unexpected checkpoint mode")
    state = checkpoint["model"]
    expected = dict(layout())
    if set(state) != set(expected):
        raise ValueError(f"Checkpoint keys differ: missing={set(expected)-set(state)}, extra={set(state)-set(expected)}")
    for name, shape in expected.items():
        t = state[name]
        if tuple(t.shape) != shape:
            raise ValueError(f"{name}: expected {shape}, got {tuple(t.shape)}")
        if name.endswith("sign_masks"):
            if t.dtype != torch.int8 or not ((t == 1) | (t == -1)).all():
                raise ValueError("Invalid signed CST masks")
        elif t.dtype != torch.float32 or not torch.isfinite(t).all():
            raise ValueError(f"{name}: expected finite FP32 master weights")
    return state

def export(state, output):
    output = Path(output)
    tmp = output.with_name(output.name + ".tmp")
    try:
        with tmp.open("xb") as f:
            f.write(b"GULEC001")
            f.write(struct.pack("<6I", D, L, H, FF, R, M))
            for name, _ in layout():
                arr = state[name].detach().contiguous().numpy()
                f.write(arr.astype("i1" if name.endswith("sign_masks") else "<f4", copy=False).tobytes())
        tmp.replace(output)
    except Exception:
        # Do not delete a pre-existing temp file owned by another export.
        raise

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.checkpoint.resolve() == args.output.resolve():
        parser.error("output must not overwrite the checkpoint")
    export(load_checkpoint(args.checkpoint), args.output)
    print(f"Exported {args.output} ({args.output.stat().st_size} bytes)")
if __name__ == "__main__":
    main()
