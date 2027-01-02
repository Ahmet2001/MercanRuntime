#ifndef MERCAN_GULEC_ENCODER_H
#define MERCAN_GULEC_ENCODER_H
#include <stdint.h>
#include <stddef.h>
#if defined(_WIN32)
#define GULEC_ENC_API
#else
#define GULEC_ENC_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

// Experimental CPU/CUDA encoder C ABI, separate from libmercan's legacy flat-token
// embedding API. IDs must come from the exact pinned V4 tokenizer. Morph IDs
// here are wire IDs [0,336], not encoder table indices [1,337].
typedef struct mercan_gulec_encoder mercan_gulec_encoder;
typedef struct mercan_gulec_encoder_unit_v1 {
    uint32_t root_count, morph_count;
    int32_t roots[64], morphs[64];
} mercan_gulec_encoder_unit_v1;

GULEC_ENC_API uint32_t mercan_gulec_encoder_api_version(void);
GULEC_ENC_API const char* mercan_gulec_encoder_last_error(void);
// Load non-executable .mercan FP32/I32 weights. CUDA library: GPU index >=0.
// Standalone CPU library: device index -1 (FP32). No automatic fallback.
// The returned model owns weights; callers serialize destruction with inference.
GULEC_ENC_API mercan_gulec_encoder* mercan_gulec_encoder_load_v1(const char* path, int32_t device_index);
GULEC_ENC_API void mercan_gulec_encoder_free_v1(mercan_gulec_encoder*);
GULEC_ENC_API uint32_t mercan_gulec_encoder_size_v1(const mercan_gulec_encoder*);
// offsets has document_count+1 entries, starts at zero, ends at unit_count.
// Nonempty documents, no implicit truncation. Each document returns a
// mean-pooled, L2-normalized 512-float vector; return 0 or -1 on error.
GULEC_ENC_API int32_t mercan_gulec_encoder_embed_v1(
    mercan_gulec_encoder*, const mercan_gulec_encoder_unit_v1* units, size_t unit_count,
    const uint32_t* offsets, size_t document_count, float* output, size_t output_capacity);
#ifdef __cplusplus
}
#endif
#endif
