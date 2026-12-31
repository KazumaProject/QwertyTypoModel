#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace sumire_qwerty {

// Exact KTV4 v1 token / tag constants (Single Source of Truth with qwerty_typo/vocab.py)
constexpr int32_t kPadId = 0;
constexpr int32_t kUnkId = 1;
constexpr int32_t kBosRoId = 2;
constexpr int32_t kBosEnId = 3;
constexpr int32_t kSepId = 4;
constexpr int32_t kSpaceId = 5;

constexpr int32_t kKeepTagId = 0;
constexpr int32_t kDeleteTagId = 1;
constexpr int32_t kSwapNextTagId = 2;
constexpr int32_t kReplaceBaseId = 3;   // 28 chars: a..z, '\'', '-'
constexpr int32_t kAppendBaseId = 31;   // 28 chars: a..z, '\'', '-'
constexpr int32_t kNumChars = 48;
constexpr int32_t kNumTags = 59;

constexpr int32_t kMaxEnLeftCtxChars = 16;
constexpr int32_t kMaxRoInputLen = 80;

struct DecoderParams {
    float tau = 0.80f;
    float max_keep_prob = 0.22f;
    float del_tau = 0.82f;
    float two_axis_max_keep = 0.04f;
    float two_axis_min_top1 = 0.38f;
};

struct EncodedInput {
    std::vector<int32_t> ids;
    int32_t edit_offset = 0;
    std::string clipped_src;
};

struct RuntimeDecodeResult {
    std::string auto_correct;
    std::vector<std::string> candidates;
    bool changed = false;
    std::string tier; // "keep" | "tier1_auto" | "tier1_broken_ro" | "tier1_lex_oov"
    float confidence = 1.0f;
};

// Encoding (100% parity with qwerty_typo.model.safe_encode_input)
EncodedInput safeEncodeInput(
    bool is_romaji,
    std::string_view left_ctx,
    std::string_view src,
    int32_t max_len
);

// Tag application & Sumire romaji-to-hiragana (100% parity with vocab.py & romaji.py)
std::string applyQwertyTags(std::string_view src, const std::vector<int32_t>& tag_ids);
std::string romajiToKana(std::string_view text, bool auto_sokuon = true, bool auto_n = true);
int countBrokenRomajiChars(std::string_view s);
bool hasBrokenRomajiCluster(std::string_view s);
bool isValidCompleteRomaji(std::string_view s);

// Standard 2-axis single-pass decoder (matches decode_qwerty_from_logits)
std::string decodeQwertyFromLogits(
    std::string_view src,
    const float* edit_logits,
    int32_t num_tags,
    bool is_romaji,
    const DecoderParams& params
);

// Production EN lexicon-gated decoder (matches qwerty_typo.runtime_decoder.decode_en_production)
RuntimeDecodeResult decodeEnProduction(
    std::string_view src,
    const float* edit_logits,
    int32_t num_tags,
    const DecoderParams& params,
    const std::function<bool(std::string_view)>& in_en_vocab,
    const std::function<bool(std::string_view)>& is_en_prefix,
    int max_k = 3,
    bool allow_oov_rescue = true
);

// Production RO 2-tier decoder (matches qwerty_typo.runtime_decoder.decode_ro_production)
RuntimeDecodeResult decodeRoProduction(
    std::string_view src,
    const float* edit_logits,
    int32_t num_tags,
    const DecoderParams& params,
    int max_k = 3
);

} // namespace sumire_qwerty
