# Experimental FlashGraph runtime, batch=1

Weights and training checkpoints stay unchanged. This is an opt-in H200-verified inference experiment; preserve the reference eager runtime. Dynamic sequence length uses the native ATen FlashAttention operator. The fixed graph cache capacity is 512, capture replay is limited to decode positions <256; beyond that, eager FlashAttention is used. Greedy and seeded top-k trace parity: 48/48 for Güleç, 48/48 for Transformer, on 12 Turkish prompts (job 1720803). No consumer-device guarantees. Cold setup is not included in warmed decoder results. No independent generation-quality benchmark.

Source files:
- decoder_opt_export.py — exact root conditioning and slot lookup export (requires old TorchScript Gulec BF16 export and the sibling architecture model.py via PYTHONPATH).
- decoder_flashgraph_export.py — wraps optimized export and original Transformer export; uses ATen internal FlashAttention op.
- decoder_flashgraph_cli.cpp — LibTorch native CLI, optional --cuda-graph 1 --context 512; default eager. Build with CUDA include/link flags and JVM-free native codec header. Use --warmup 0 for direct cold start if desired; cold parity benchmark explicitly used --warmup 4.

Reproducible job scripts (under $GULEC_ROOT/versions/vMTP/jobs): gulec_decoder_opt_v2_20261220.slurm, gulec_flash_probe_20261220.slurm, gulec_decoder_flashgraph_20261220.slurm, gulec_flashgraph_cli_20261220.slurm. Reports in ../../benchmarks/RESULTS_DECODER_OPT_20261220.md.

H200 validated graph export: $GULEC_ROOT/versions/vMTP/runs/decoder_flashgraph_1720803/g_graph.pt. CLI package job: 1720804 (only publish verified checksums after smoke completes). For short one-shot requests, eager mode remains default because capture/setup can offset generation speed; use graph for a warmed long-lived process.
