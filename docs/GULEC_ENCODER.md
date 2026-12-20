# Gulec K1 T-Free Fused CST encoder (1717933)

This is a separate native inference path in libmercan, not a causal decoder
or a drop-in LFM3 replacement. It preserves the trained architecture:
512 hidden, 10 pre-RMSNorm layers, 8 x 64 heads, noncausal attention, split-half
RoPE (base 10000), biasless packed QKV and FFN (2048, GELU tanh), final RMSNorm.
Lexical composition uses ordered signed root pooling, root RMSNorm, a folded
338 x 512 morph table, ordered morph pooling, and a zero-morph bypass of the
second RMSNorm. The original 64 x 512 sign mask is exported, never regenerated.
This is the fused variant, not the separate singleton-bypass reparameterization.

## Export and run

On a machine with PyTorch and the original checkpoint:

    python scripts/export_gulec.py /path/to/tfree_fused_full_graph_final.pt encoder.gulec

The regular checkpoint of the same experiment is also supported. BPE and
other variants are rejected. The exporter checks schema, keys, shapes, FP32
weights and sign masks; the optimizer is not exported. The binary GULEC001
format is an explicitly separate fixed-layout little-endian FP32 artifact,
not GGUF/.mercan v1. Only locally trusted artifacts should be loaded.

After building MercanRuntime, provide one already-tokenized document:

    printf '9 |\n11 12 | 0 3\n13 |\n' > units.txt
    mercan gulec encoder.gulec units.txt

The sample IDs are synthetic, not a text tokenizer example. Each line is a
K1 unit: ordered root IDs 0..31999, a pipe, ordered raw morph IDs 0..336.
The runtime shifts morph IDs by +1 (0 is embedding padding). It returns one
512-float contextual vector per unit, without a sentence pooling assumption.
Positions start at zero on each call; separate documents require separate
calls. The explicit current limit is 2048 units per call (no truncation).

The exact corpus tokenizer contract is gulec_mixed_root_control_v4,
Zemberek 0.21.0 commit cf13c7c8736724c7ac822b31b347647b0547c1a4,
surface vocabulary SHA-256 72412d981dac65a29d1767bc98821fc2bcffc2de53c534e7c719598515bfb600,
morph contract SHA-256 46a3d84314a0db66c37b848ea3318f63b7608b31e51b681e9da58726b26cd2a1.
The encoder does not guess IDs from NedoLM's or LFM3's tokenizer. The
raw-text tokenizer adapter and its pinned assets must be integrated and
validated separately. The later Gulec tokenizer policy is not assumed to be
identical to this run's manifest.

## Native integration and verification

Public C API in mercan.h: mercan_gulec_load, mercan_gulec_encode,
mercan_gulec_free and mercan_gulec_last_error. A caller supplies flat ID
arrays and units+1 offsets. Each call processes one document with no cache;
the loaded model is read-only. Built as part of libmercan (also its iOS
framework build); existing chat model loading and decode are unchanged.

Current implementation is FP32 CPU reference inference, with Accelerate
matrix multiplication on Apple and a portable scalar path elsewhere.
No Metal/CUDA graph optimization, BF16 training-rounding parity, quantization,
raw-text tokenizer, Swift UI integration, or sentence embedding head is
claimed. The training CUDA graph is an optimizer scheduling technique, not
an inference architecture feature.

Run real-checkpoint FP32 parity and invalid-ID checks:

    python tests/gulec_checkpoint_parity.py /path/to/tfree_fused_full_graph_final.pt /path/to/mercan

The test uses direct PyTorch attention and the original tensor names,
including singleton, multi-root, zero-morph and multi-morph cases.
The checkpoint itself is not included in the repository.
