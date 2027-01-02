#pragma once
// Shared, dependency-free C++17 contracts for the existing Gulec V4 profiles.
// A profile describes a verified geometry, not permission to load arbitrary weights.
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <limits>

namespace gulec {
enum class ModelKind { encoder, decoder_vmtp };
struct ModelConfig {
    ModelKind kind;
    std::size_t width, layers, heads, feed_forward, max_context;
    std::size_t lexical_vocab, morph_vocab, max_slots;
    constexpr std::size_t head_width() const { return heads ? width / heads : 0; }
    constexpr bool valid() const {
        return width && layers && heads && width % heads == 0 &&
            head_width() % 2 == 0 && feed_forward &&
            lexical_vocab >= 4 && morph_vocab &&
            lexical_vocab <= std::size_t(std::numeric_limits<std::int32_t>::max()) - 2 &&
            morph_vocab <= std::size_t(std::numeric_limits<std::int32_t>::max()) - 2 - lexical_vocab &&
            max_slots && max_slots <= 64;
    }
};
// Encoder benchmark has ragged inputs, no published fixed runtime context limit.
inline constexpr ModelConfig encoder_v4{ModelKind::encoder,512,10,8,2048,0,32000,337,64};
inline constexpr ModelConfig decoder_v4{ModelKind::decoder_vmtp,896,28,14,3456,4096,32000,337,64};
static_assert(encoder_v4.valid() && decoder_v4.valid(), "invalid Gulec geometry");
struct V4 {
    static constexpr std::int32_t lexical_vocab = 32000;
    static constexpr std::int32_t morph_vocab = 337;
    static constexpr std::int32_t bos = 1;
    static constexpr std::int32_t first_lexical = 3;
    static constexpr std::int32_t start = lexical_vocab + morph_vocab;
    static constexpr std::int32_t end = start + 1;
    static constexpr std::size_t max_slots = 64;
    static constexpr std::size_t max_frame = max_slots + 2;
    static constexpr bool lexical(std::int64_t id) {
        return id >= first_lexical && id < lexical_vocab;
    }
    static constexpr bool morph(std::int64_t id) {
        return id >= 0 && id < morph_vocab;
    }
    static constexpr bool serialized_morph(std::int64_t id) {
        return id >= lexical_vocab && id < start;
    }
};
static_assert(encoder_v4.lexical_vocab == V4::lexical_vocab &&
              decoder_v4.lexical_vocab == V4::lexical_vocab &&
              encoder_v4.morph_vocab == V4::morph_vocab &&
              decoder_v4.morph_vocab == V4::morph_vocab, "V4 vocab mismatch");

// Fixed-capacity canonical frame. Morph IDs inside Unit are zero-based.
struct Unit {
    std::size_t root_count = 0, morph_count = 0;
    std::array<std::int32_t,V4::max_slots> roots{}, morphs{};
};
inline void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
}
inline void validate(const Unit& u, bool allow_bos = false) {
    require(u.root_count > 0 && u.root_count <= V4::max_slots &&
            u.morph_count <= V4::max_slots-u.root_count, "invalid V4 slot count");
    for (std::size_t i=0;i<u.root_count;++i)
        require(V4::lexical(u.roots[i]) ||
                (allow_bos && u.root_count==1 && u.morph_count==0 && u.roots[i]==V4::bos),
                "invalid V4 lexical ID");
    for (std::size_t i=0;i<u.morph_count;++i)
        require(V4::morph(u.morphs[i]), "invalid V4 morph ID");
}
// Parse exactly one complete frame; stream segmentation is owned by the caller.
template<class Id> Unit parse_frame(const Id* ids, std::size_t count, bool allow_bos=false) {
    require(ids && count>0 && count<=V4::max_frame, "invalid V4 frame length");
    Unit u;
    if(count==1) {
        require(V4::lexical(ids[0]) || (allow_bos && ids[0]==V4::bos), "invalid V4 singleton");
        u.root_count=1; u.roots[0]=static_cast<std::int32_t>(ids[0]); return u;
    }
    require(ids[0]==V4::start, "missing V4 start");
    std::size_t i=1;
    while(i<count && V4::lexical(ids[i])) {
        require(u.root_count<V4::max_slots, "too many V4 roots");
        u.roots[u.root_count++]=static_cast<std::int32_t>(ids[i++]);
    }
    while(i<count && V4::serialized_morph(ids[i])) {
        require(u.root_count+u.morph_count<V4::max_slots, "too many V4 slots");
        u.morphs[u.morph_count++]=static_cast<std::int32_t>(ids[i++]-V4::lexical_vocab);
    }
    require(u.root_count>0 && u.root_count+u.morph_count>1 &&
            i+1==count && ids[i]==V4::end, "noncanonical or incomplete V4 frame");
    return u;
}
template<class Id> std::size_t write_frame(const Unit& u, Id* out, std::size_t capacity, bool allow_bos=false) {
    validate(u,allow_bos);
    const auto n=u.root_count+u.morph_count;
    const auto needed=n==1 ? 1 : n+2;
    require(out && capacity>=needed, "V4 frame output too small");
    std::size_t i=0;
    if(n>1) out[i++]=V4::start;
    for(std::size_t j=0;j<u.root_count;++j) out[i++]=u.roots[j];
    for(std::size_t j=0;j<u.morph_count;++j) out[i++]=V4::lexical_vocab+u.morphs[j];
    if(n>1) out[i++]=V4::end;
    return i;
}
} // namespace gulec
