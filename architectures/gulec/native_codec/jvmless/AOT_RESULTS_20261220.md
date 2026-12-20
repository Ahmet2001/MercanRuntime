# Zemberek 0.21.0 AOT codec (JVM-free execution)
2026-12-20. Job 7261883 completed exit 0:0, run 52s; GraalVM CE 25.0.2 AOT shared library build took 40.9s. Exact existing NativeMorph.java from job 1720475; Graal exports via C entrypoints and a C shim matching the native morphology ABI. Existing Rust BPE and C++ mixed codec unchanged. No JVM or Python needed at inference time; generated library embeds Graal native runtime and Zemberek 0.21 data, not a pure Rust reimplementation. ldd of shim resolved libgulec_morph_aot.so, libc, libz, loader, no libjvm. Java remains build-time dependency.

| Test | Result |
|---|---:|
| 300 input mixed-token ID, lexical BPE and byte round-trip comparisons | 300/300 |
| historical committed output traces | 48/48 |
| decoded trace units | 2940/2940 |
| init ms | 285.544 |
| accumulated encode ms | 871.741 |
| warm encode ms | 253.257 |
| warm encoded token checksum | 12246 |

Init and first encode stages are not directly comparable to JNI (AOT morphology initialization is lazy); combined init + encode 1157.285ms vs previous separate JNI run 1456.175ms. No general throughput claim. The first artifact includes broad resource patterns and is 239 MiB (library file 249.68 MB). Lean build 7261901 submitted separately, no replacement of validated artifact until parity gate. H200 paired ABBA job 1720618 submitted: 2 JNI and 2 AOT repeats of the full 48-measurement benchmark, exact committed trace and output comparisons before aggregate. Production JNI source/binary unchanged pending GPU compatibility and timing tests.

Build attempts: 7261734 aborted because warmup used obsolete morph tags; 7261742 failed at native-image default Java main lookup; fixed with no-op main and regenerated warmup from valid analysis rows. All artifacts under versions/vMTP/runs/aot_morph_7261883 (libgulec_morph_aot.so, libgulec_morph_shim.so, result.tsv).
