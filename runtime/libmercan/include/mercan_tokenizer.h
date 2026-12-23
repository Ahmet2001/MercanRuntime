#ifndef MERCAN_TOKENIZER_H
#define MERCAN_TOKENIZER_H

#include "mercan_arch.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MERCAN_TOKENIZER_ABI_VERSION 1u

enum mercan_tokenizer_flags_v1 {
    /* Tokenization is implemented by the compiled inference backend. */
    MERCAN_TOKENIZER_BACKEND_MANAGED = 1ull << 0,
    MERCAN_TOKENIZER_BUILTIN = 1ull << 1,
    MERCAN_TOKENIZER_PROGRAM_V1 = 1ull << 2,
    MERCAN_TOKENIZER_PREVIEW = 1ull << 3,
};

/* Structured text codec. encode returns required program count, with no
 * output on insufficient capacity. realize returns bytes and the accepted
 * program (possibly an architecture-defined lexical fallback). A successful
 * realization must be committed instead of the original invalid program.
 * Open copies any model metadata assets it needs before the view expires.
 */
typedef struct mercan_program_tokenizer_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    void * (*open)(const mercan_metadata_v1 * metadata);
    void (*close)(void * state);
    int32_t (*encode)(void * state, const char * text, size_t length,
                      mercan_program_v1 * output, int32_t capacity);
    int32_t (*realize)(void * state, const mercan_program_v1 * predicted,
                       mercan_program_v1 * accepted, char * output, int32_t capacity);
    const char * (*last_error)(void);
} mercan_program_tokenizer_v1;

typedef struct mercan_tokenizer_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    const char * name;
    const char * display_name;
    uint64_t flags;

    int (*probe)(const mercan_metadata_v1 * metadata);
    int (*validate)(const mercan_metadata_v1 * metadata, char * error, size_t error_capacity);

    /*
     * Optional external tokenizer lifecycle. If create/encode/decode_piece are NULL,
     * Mercan falls back to the compiled backend tokenizer.
     */
    void * (*create)(const mercan_metadata_v1 * metadata, char * error, size_t error_capacity);
    void (*destroy)(void * state);
    int32_t (*encode)(void * state, const char * text, size_t text_len,
                      bool add_special, bool parse_special,
                      mercan_token * out_tokens, int32_t capacity);
    int32_t (*decode_piece)(void * state, mercan_token token,
                            char * out, int32_t capacity, bool special);
    const mercan_program_tokenizer_v1 * program;
} mercan_tokenizer_v1;

/* Minimum v1 descriptor prefix: identity and flags. All callbacks are optional. */
#define MERCAN_TOKENIZER_V1_BASE_SIZE ((size_t) offsetof(mercan_tokenizer_v1, probe))
#define MERCAN_TOKENIZER_HAS_V1(desc, member) \
    ((desc) != NULL && (desc)->struct_size >= \
        (offsetof(mercan_tokenizer_v1, member) + sizeof((desc)->member)))

MERCAN_API int mercan_tokenizer_register_v1(const mercan_tokenizer_v1 * tokenizer);
MERCAN_API const mercan_tokenizer_v1 * mercan_tokenizer_find_v1(const char * name);
MERCAN_API size_t mercan_tokenizer_count_v1(void);
MERCAN_API const mercan_tokenizer_v1 * mercan_tokenizer_at_v1(size_t index);

#ifdef __cplusplus
}
#endif

#endif
