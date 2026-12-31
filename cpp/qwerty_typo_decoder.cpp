#include "qwerty_typo_decoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace sumire_qwerty {
namespace {

constexpr std::array<char, 28> kEditTargetChars = {
    'a','b','c','d','e','f','g','h','i','j','k','l','m',
    'n','o','p','q','r','s','t','u','v','w','x','y','z',
    '\'', '-'
};

constexpr int32_t kRoDisallowedReplaceApos = 29; // $REPLACE_'
constexpr int32_t kRoDisallowedAppendApos = 57;  // $APPEND_'

int32_t charToId(char ch) {
    if (ch == '_') return kSpaceId;
    if (ch >= 'a' && ch <= 'z') return 6 + (ch - 'a');
    if (ch >= '0' && ch <= '9') return 32 + (ch - '0');
    switch (ch) {
        case '\'': return 42;
        case '-':  return 43;
        case '.':  return 44;
        case ',':  return 45;
        case '?':  return 46;
        case '!':  return 47;
        default:   return kUnkId;
    }
}

char toLowerAscii(char ch) {
    return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

bool isAppendTag(int32_t tid) { return tid >= kAppendBaseId && tid < kAppendBaseId + 28; }
bool isReplaceTag(int32_t tid) { return tid >= kReplaceBaseId && tid < kReplaceBaseId + 28; }

bool isValidTagAtPos(int32_t pos, int32_t tid, int32_t src_len) {
    if (tid == kKeepTagId) return true;
    if (pos == 0 && !isAppendTag(tid)) return false;
    if (tid == kSwapNextTagId && (pos == 0 || pos >= src_len)) return false;
    if ((tid == kDeleteTagId || isReplaceTag(tid)) && pos == 0) return false;
    return true;
}

bool isSokuonConsonant(char ch) {
    switch (ch) {
        case 'b': case 'c': case 'd': case 'f': case 'g': case 'h': case 'j':
        case 'k': case 'l': case 'm': case 'p': case 'q': case 'r': case 's':
        case 't': case 'v': case 'w': case 'x': case 'y': case 'z':
            return true;
        default:
            return false;
    }
}

struct RomajiEntry {
    const char* key;
    const char* kana;
};

constexpr RomajiEntry kRomajiEntries[] = {
#include "sumire_romaji_table.inc"
};

const std::unordered_map<std::string_view, std::string_view>& romajiMap() {
    static const std::unordered_map<std::string_view, std::string_view> m = []() {
        std::unordered_map<std::string_view, std::string_view> map;
        map.reserve(sizeof(kRomajiEntries) / sizeof(kRomajiEntries[0]));
        for (const auto& e : kRomajiEntries) {
            map.emplace(e.key, e.kana);
        }
        return map;
    }();
    return m;
}

const std::unordered_set<std::string_view>& validPendingTails() {
    static const std::unordered_set<std::string_view> s = {
        "b","c","d","f","g","h","j","k","l","m","n","p","q","r","s","t","v","w","x","y","z",
        "by","ch","cy","dh","dw","dy","fy","gw","gy","hw","hy","jy","kw","ky","lt","ly","my",
        "nn","ny","py","ry","sh","sw","sy","th","ts","tw","ty","vy","wh","wy","xt","xy","zw","zy",
    };
    return s;
}

// Decode a single UTF-8 codepoint starting at s[pos], returning length in bytes.
uint32_t decodeUtf8(std::string_view s, size_t pos, size_t& byte_len) {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        byte_len = 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        byte_len = 2;
        return ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        byte_len = 3;
        return ((b0 & 0x0Fu) << 12) |
               ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
               (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        byte_len = 4;
        return ((b0 & 0x07u) << 18) |
               ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
               ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
               (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
    }
    byte_len = 1;
    return b0;
}

bool isHiraganaOkCp(uint32_t cp) {
    // U+3041..U+3096 or U+30FC ('ー')
    return (cp >= 0x3041u && cp <= 0x3096u) || cp == 0x30FCu;
}

void computeSoftmaxProbs(
    const float* edit_logits,
    int32_t seq_len,
    int32_t num_tags,
    bool is_romaji,
    std::vector<float>& out_probs
) {
    out_probs.assign(static_cast<size_t>(seq_len) * num_tags, 0.0f);
    for (int32_t pos = 0; pos < seq_len; ++pos) {
        const float* row = edit_logits + static_cast<size_t>(pos) * num_tags;
        float* prow = out_probs.data() + static_cast<size_t>(pos) * num_tags;
        float max_v = -1e30f;
        for (int32_t t = 0; t < num_tags; ++t) {
            float v = (is_romaji && (t == kRoDisallowedReplaceApos || t == kRoDisallowedAppendApos))
                ? -1e9f : row[t];
            if (v > max_v) max_v = v;
        }
        float sum = 0.0f;
        for (int32_t t = 0; t < num_tags; ++t) {
            float v = (is_romaji && (t == kRoDisallowedReplaceApos || t == kRoDisallowedAppendApos))
                ? -1e9f : row[t];
            float e = std::exp(v - max_v);
            prow[t] = e;
            sum += e;
        }
        const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
        for (int32_t t = 0; t < num_tags; ++t) {
            prow[t] *= inv;
        }
    }
}

struct DecodeOut {
    std::string text;
    float confidence = 1.0f;
    std::vector<int32_t> tags;
};

DecodeOut decodeWithProbs(
    std::string_view src,
    const std::vector<float>& probs,
    int32_t num_tags,
    float tau,
    float max_keep_prob,
    float del_tau,
    float two_axis_max_keep,
    float two_axis_min_top1,
    float bos_tau = -1.0f,
    float bos_max_keep_prob = -1.0f
) {
    const int32_t src_len = static_cast<int32_t>(src.size());
    const int32_t seq_len = src_len + 1;
    std::vector<int32_t> tags(static_cast<size_t>(seq_len), kKeepTagId);
    float min_edit_prob = 1.0f;
    bool any_edit = false;

    for (int32_t pos = 0; pos < seq_len; ++pos) {
        const float* p = probs.data() + static_cast<size_t>(pos) * num_tags;
        int32_t top_id = 0;
        float top_prob = p[0];
        for (int32_t t = 1; t < num_tags; ++t) {
            if (p[t] > top_prob) {
                top_prob = p[t];
                top_id = t;
            }
        }
        if (top_id == kKeepTagId) continue;
        if (!isValidTagAtPos(pos, top_id, src_len)) continue;
        const float keep_prob = p[kKeepTagId];
        bool ok = false;
        if (pos == 0 && bos_tau >= 0.0f) {
            const float eff_mkp = bos_max_keep_prob >= 0.0f ? bos_max_keep_prob : max_keep_prob;
            ok = (top_prob >= bos_tau) && (keep_prob <= eff_mkp);
        } else {
            const float eff_tau = (top_id == kDeleteTagId) ? del_tau : tau;
            const bool axis1 = (top_prob >= eff_tau) && (keep_prob <= max_keep_prob);
            const bool axis2 = (keep_prob <= two_axis_max_keep) && (top_prob >= two_axis_min_top1);
            ok = axis1 || axis2;
        }
        if (ok) {
            tags[pos] = top_id;
            any_edit = true;
            if (top_prob < min_edit_prob) min_edit_prob = top_prob;
        }
    }
    return DecodeOut{applyQwertyTags(src, tags), any_edit ? min_edit_prob : 1.0f, std::move(tags)};
}

struct BranchOpt {
    float prob;
    int32_t pos;
    int32_t tid;
};

std::vector<std::pair<std::string, float>> generateTopKWithProbs(
    std::string_view src,
    const std::vector<float>& probs,
    int32_t num_tags,
    float tau,
    float max_keep_prob,
    float del_tau,
    float two_axis_max_keep,
    float two_axis_min_top1,
    int max_k,
    float min_branch_prob,
    float bos_tau = -1.0f,
    float bos_max_keep_prob = -1.0f
) {
    DecodeOut prim = decodeWithProbs(
        src, probs, num_tags, tau, max_keep_prob, del_tau,
        two_axis_max_keep, two_axis_min_top1, bos_tau, bos_max_keep_prob
    );
    std::vector<std::pair<std::string, float>> ranked;
    ranked.reserve(std::max(1, max_k));
    ranked.emplace_back(prim.text, prim.confidence);
    if (max_k <= 1) return ranked;

    std::unordered_set<std::string> seen;
    seen.insert(prim.text);

    const int32_t src_len = static_cast<int32_t>(src.size());
    const int32_t seq_len = src_len + 1;
    const float branch_keep_cap = std::max(0.30f, max_keep_prob + 0.10f);

    std::vector<BranchOpt> options;
    for (int32_t pos = 0; pos < seq_len; ++pos) {
        const float* p = probs.data() + static_cast<size_t>(pos) * num_tags;
        if (p[kKeepTagId] > branch_keep_cap) continue;

        std::vector<int32_t> order(static_cast<size_t>(num_tags));
        for (int32_t t = 0; t < num_tags; ++t) order[t] = t;
        const int32_t k_pick = std::min<int32_t>(4, num_tags);
        std::partial_sort(order.begin(), order.begin() + k_pick, order.end(),
                          [p](int32_t a, int32_t b) { return p[a] > p[b]; });
        for (int32_t j = 0; j < k_pick; ++j) {
            const int32_t tid = order[j];
            if (tid == kKeepTagId) continue;
            if (!isValidTagAtPos(pos, tid, src_len)) continue;
            if (p[tid] >= min_branch_prob) {
                options.push_back(BranchOpt{p[tid], pos, tid});
            }
        }
    }

    std::sort(options.begin(), options.end(), [](const BranchOpt& a, const BranchOpt& b) {
        if (a.prob != b.prob) return a.prob > b.prob;
        if (a.pos != b.pos) return a.pos < b.pos;
        return a.tid < b.tid;
    });

    for (const auto& opt : options) {
        if (static_cast<int>(ranked.size()) >= max_k) break;
        if (prim.tags[opt.pos] == opt.tid) continue;
        std::vector<int32_t> mod = prim.tags;
        mod[opt.pos] = opt.tid;
        std::string cand = applyQwertyTags(src, mod);
        if (seen.insert(cand).second) {
            ranked.emplace_back(std::move(cand), opt.prob);
        }
    }
    return ranked;
}

bool isUnambiguousContractionDrop(std::string_view s) {
    static const std::unordered_set<std::string_view> drops = {
        "dont","didnt","doesnt","isnt","arent","wasnt","werent",
        "hasnt","havent","hadnt","wouldnt","couldnt","shouldnt",
        "youre","theyre","youve","weve","theyve","youll","theyll",
        "youd","theyd","whats","thats","heres","theres","whos",
        "im","ive","cant","wont",
    };
    return drops.count(s) > 0;
}

bool isValidEnTarget(
    std::string_view w,
    const std::function<bool(std::string_view)>& in_en_vocab
) {
    if (w.empty()) return false;
    if (in_en_vocab && in_en_vocab(w)) return true;
    const size_t apos = w.find('\'');
    if (apos != std::string_view::npos) {
        std::string stripped;
        stripped.reserve(w.size());
        for (char ch : w) {
            if (ch != '\'') stripped.push_back(ch);
        }
        return isUnambiguousContractionDrop(stripped);
    }
    return false;
}

} // namespace

EncodedInput safeEncodeInput(
    bool is_romaji,
    std::string_view left_ctx,
    std::string_view src,
    int32_t max_len
) {
    EncodedInput out;
    if (!is_romaji) {
        const int32_t ctx_budget = std::min(kMaxEnLeftCtxChars, std::max(0, max_len - 3));
        std::string_view ctx = left_ctx;
        if (ctx_budget == 0) {
            ctx = "";
        } else if (static_cast<int32_t>(ctx.size()) > ctx_budget) {
            ctx = ctx.substr(ctx.size() - ctx_budget);
        }
        const int32_t max_src = std::max(1, max_len - static_cast<int32_t>(ctx.size()) - 2);
        out.clipped_src = std::string(src.substr(0, static_cast<size_t>(max_src)));
        out.ids.reserve(ctx.size() + out.clipped_src.size() + 2);
        out.ids.push_back(kBosEnId);
        for (char ch : ctx) out.ids.push_back(charToId(ch));
        out.edit_offset = static_cast<int32_t>(out.ids.size());
        out.ids.push_back(kSepId);
        for (char ch : out.clipped_src) out.ids.push_back(charToId(ch));
        return out;
    }
    const int32_t max_src = std::min(kMaxRoInputLen, std::max(1, max_len - 1));
    out.clipped_src = std::string(src.substr(0, static_cast<size_t>(max_src)));
    out.ids.reserve(out.clipped_src.size() + 1);
    out.ids.push_back(kBosRoId);
    for (char ch : out.clipped_src) out.ids.push_back(charToId(ch));
    out.edit_offset = 0;
    return out;
}

std::string applyQwertyTags(std::string_view src, const std::vector<int32_t>& tag_ids) {
    if (tag_ids.size() != src.size() + 1) {
        return std::string(src);
    }
    std::string out;
    out.reserve(src.size() + 4);
    const int32_t bos_t = tag_ids[0];
    if (isAppendTag(bos_t)) {
        out.push_back(kEditTargetChars[bos_t - kAppendBaseId]);
    }
    const size_t n = src.size();
    size_t i = 0;
    while (i < n) {
        const int32_t t = tag_ids[i + 1];
        if (t == kSwapNextTagId && i + 1 < n) {
            out.push_back(src[i + 1]);
            out.push_back(src[i]);
            const int32_t next_t = tag_ids[i + 2];
            if (isAppendTag(next_t)) {
                out.push_back(kEditTargetChars[next_t - kAppendBaseId]);
            }
            i += 2;
            continue;
        }
        if (t == kKeepTagId) {
            out.push_back(src[i]);
        } else if (t == kDeleteTagId) {
            // drop char
        } else if (isReplaceTag(t)) {
            out.push_back(kEditTargetChars[t - kReplaceBaseId]);
        } else if (isAppendTag(t)) {
            out.push_back(src[i]);
            out.push_back(kEditTargetChars[t - kAppendBaseId]);
        } else {
            out.push_back(src[i]);
        }
        ++i;
    }
    return out;
}

std::string romajiToKana(std::string_view text, bool auto_sokuon, bool auto_n) {
    std::string s;
    s.reserve(text.size());
    for (char ch : text) s.push_back(toLowerAscii(ch));

    const auto& map = romajiMap();
    std::string out;
    out.reserve(s.size() * 2);
    size_t idx = 0;
    const size_t n = s.size();
    while (idx < n) {
        const char cur = s[idx];
        const char nxt = (idx + 1 < n) ? s[idx + 1] : '\0';
        if (auto_sokuon && idx + 3 <= n && s.compare(idx, 3, "tch") == 0) {
            out.append("っ");
            ++idx;
            continue;
        }
        if (auto_sokuon && isSokuonConsonant(cur) && cur == nxt) {
            if (cur == 'w' && idx + 3 <= n && s.compare(idx, 3, "www") == 0) {
                out.append("www");
                idx += 3;
                continue;
            }
            out.append("っ");
            ++idx;
            continue;
        }
        if (auto_n && cur == 'n' && nxt >= 'a' && nxt <= 'z' &&
            nxt != 'a' && nxt != 'i' && nxt != 'u' && nxt != 'e' && nxt != 'o' && nxt != 'y' && nxt != 'n') {
            out.append("ん");
            ++idx;
            continue;
        }
        bool matched = false;
        const size_t max_l = std::min<size_t>(4, n - idx);
        for (size_t len = max_l; len >= 1; --len) {
            auto it = map.find(std::string_view(s.data() + idx, len));
            if (it != map.end()) {
                out.append(it->second);
                idx += len;
                matched = true;
                break;
            }
        }
        if (!matched) {
            out.push_back(cur);
            ++idx;
        }
    }
    return out;
}

int countBrokenRomajiChars(std::string_view s) {
    if (s.empty()) return 0;
    const std::string kana = romajiToKana(s);
    // Split UTF-8 codepoints to detect trailing non-hiragana ASCII tail cleanly
    std::vector<std::pair<size_t, size_t>> cps; // (byte_offset, byte_len)
    std::vector<bool> ok;
    for (size_t p = 0; p < kana.size();) {
        size_t blen = 1;
        const uint32_t cp = decodeUtf8(kana, p, blen);
        cps.emplace_back(p, blen);
        ok.push_back(isHiraganaOkCp(cp));
        p += blen;
    }
    size_t tail_idx = cps.size();
    while (tail_idx > 0 && !ok[tail_idx - 1]) {
        --tail_idx;
    }
    int bad_body = 0;
    for (size_t i = 0; i < tail_idx; ++i) {
        if (!ok[i]) ++bad_body;
    }
    if (tail_idx == cps.size()) return bad_body;
    const size_t tail_byte_start = cps[tail_idx].first;
    const std::string_view tail_sv(kana.data() + tail_byte_start, kana.size() - tail_byte_start);
    if (validPendingTails().count(tail_sv) > 0) {
        return bad_body;
    }
    return bad_body + static_cast<int>(cps.size() - tail_idx);
}

bool hasBrokenRomajiCluster(std::string_view s) {
    return countBrokenRomajiChars(s) > 0;
}

bool isValidCompleteRomaji(std::string_view s) {
    if (s.empty()) return false;
    const std::string kana = romajiToKana(s);
    if (kana.empty()) return false;
    for (size_t p = 0; p < kana.size();) {
        size_t blen = 1;
        const uint32_t cp = decodeUtf8(kana, p, blen);
        if (!isHiraganaOkCp(cp)) return false;
        p += blen;
    }
    return true;
}

std::string decodeQwertyFromLogits(
    std::string_view src,
    const float* edit_logits,
    int32_t num_tags,
    bool is_romaji,
    const DecoderParams& params
) {
    if (!edit_logits || num_tags <= 0) return std::string(src);
    std::vector<float> probs;
    computeSoftmaxProbs(edit_logits, static_cast<int32_t>(src.size()) + 1, num_tags, is_romaji, probs);
    return decodeWithProbs(
        src, probs, num_tags,
        params.tau, params.max_keep_prob, params.del_tau,
        params.two_axis_max_keep, params.two_axis_min_top1
    ).text;
}

RuntimeDecodeResult decodeEnProduction(
    std::string_view src,
    const float* edit_logits,
    int32_t num_tags,
    const DecoderParams& params,
    const std::function<bool(std::string_view)>& in_en_vocab,
    const std::function<bool(std::string_view)>& is_en_prefix,
    int max_k,
    bool allow_oov_rescue
) {
    RuntimeDecodeResult res;
    res.auto_correct = std::string(src);
    res.candidates = {std::string(src)};
    res.tier = "keep";
    if (src.empty() || !edit_logits || num_tags <= 0) return res;

    const bool is_drop = isUnambiguousContractionDrop(src);
    if (in_en_vocab && in_en_vocab(src) && !is_drop) {
        return res;
    }

    std::vector<float> probs;
    computeSoftmaxProbs(edit_logits, static_cast<int32_t>(src.size()) + 1, num_tags, false, probs);

    if (is_en_prefix && is_en_prefix(src) && !is_drop) {
        DecodeOut strict = decodeWithProbs(
            src, probs, num_tags,
            std::max(params.tau, 0.86f),
            std::min(params.max_keep_prob, 0.10f),
            std::max(params.del_tau, 0.86f),
            std::min(params.two_axis_max_keep, 0.02f),
            std::max(params.two_axis_min_top1, 0.50f)
        );
        const bool starts_with_src = strict.text.size() >= src.size() && strict.text.compare(0, src.size(), src) == 0;
        if (strict.text != src && !starts_with_src && isValidEnTarget(strict.text, in_en_vocab)) {
            res.auto_correct = strict.text;
            res.candidates = {strict.text};
            if (max_k > 1) res.candidates.emplace_back(src);
            res.changed = true;
            res.tier = "tier1_auto";
            res.confidence = strict.confidence;
        }
        return res;
    }

    DecodeOut primary = decodeWithProbs(
        src, probs, num_tags,
        params.tau, params.max_keep_prob, params.del_tau,
        params.two_axis_max_keep, params.two_axis_min_top1
    );
    std::vector<std::pair<std::string, float>> valid_cands;
    std::unordered_set<std::string> seen;
    if (primary.text != src && isValidEnTarget(primary.text, in_en_vocab)) {
        seen.insert(primary.text);
        valid_cands.emplace_back(primary.text, primary.confidence);
    }

    if (allow_oov_rescue) {
        auto loose = generateTopKWithProbs(
            src, probs, num_tags,
            std::min(params.tau, 0.48f),
            std::max(params.max_keep_prob, 0.48f),
            std::min(params.del_tau, 0.62f),
            std::max(params.two_axis_max_keep, 0.08f),
            std::min(params.two_axis_min_top1, 0.34f),
            6, 0.10f
        );
        for (const auto& [cand, conf] : loose) {
            if (cand != src && !seen.count(cand) && isValidEnTarget(cand, in_en_vocab)) {
                seen.insert(cand);
                valid_cands.emplace_back(cand, conf);
            }
        }
    }

    if (valid_cands.empty()) return res;
    res.auto_correct = valid_cands[0].first;
    res.confidence = valid_cands[0].second;
    res.changed = (res.auto_correct != src);
    res.tier = (res.auto_correct == primary.text) ? "tier1_auto" : "tier1_lex_oov";
    res.candidates.clear();
    for (size_t i = 0; i < valid_cands.size() && static_cast<int>(res.candidates.size()) < max_k; ++i) {
        res.candidates.push_back(valid_cands[i].first);
    }
    if (static_cast<int>(res.candidates.size()) < max_k &&
        std::find(res.candidates.begin(), res.candidates.end(), std::string(src)) == res.candidates.end()) {
        res.candidates.emplace_back(src);
    }
    return res;
}

RuntimeDecodeResult decodeRoProduction(
    std::string_view src,
    const float* edit_logits,
    int32_t num_tags,
    const DecoderParams& params,
    int max_k
) {
    RuntimeDecodeResult res;
    res.auto_correct = std::string(src);
    res.candidates = {std::string(src)};
    res.tier = "keep";
    if (src.empty() || !edit_logits || num_tags <= 0) return res;

    std::vector<float> probs;
    computeSoftmaxProbs(edit_logits, static_cast<int32_t>(src.size()) + 1, num_tags, true, probs);

    const int src_bad = countBrokenRomajiChars(src);
    const bool is_broken = src_bad > 0;
    const std::string src_kana = romajiToKana(src);

    if (is_broken) {
        const float tau_t1 = std::max(0.68f, params.tau - 0.14f);
        const float mkp_t1 = std::min(0.32f, params.max_keep_prob + 0.12f);
        const float del_t1 = std::max(0.76f, params.del_tau - 0.08f);
        DecodeOut p1 = decodeWithProbs(
            src, probs, num_tags, tau_t1, mkp_t1, del_t1,
            params.two_axis_max_keep, params.two_axis_min_top1
        );
        const int pred_bad = countBrokenRomajiChars(p1.text);
        if (p1.text != src && (pred_bad == 0 || pred_bad < src_bad)) {
            res.auto_correct = p1.text;
            res.changed = true;
            res.tier = "tier1_broken_ro";
            res.confidence = p1.confidence;
        }
    } else {
        const float tau_t1 = std::max(0.92f, params.tau + 0.04f);
        const float mkp_t1 = std::min(0.08f, params.max_keep_prob);
        const float del_t1 = std::max(0.90f, params.del_tau);
        DecodeOut p1 = decodeWithProbs(
            src, probs, num_tags, tau_t1, mkp_t1, del_t1,
            std::min(0.02f, params.two_axis_max_keep),
            std::max(0.45f, params.two_axis_min_top1),
            0.96f, 0.03f
        );
        if (p1.text != src && isValidCompleteRomaji(p1.text) && romajiToKana(p1.text) != src_kana) {
            res.auto_correct = p1.text;
            res.changed = true;
            res.tier = "tier1_auto";
            res.confidence = p1.confidence;
        }
    }

    // Tier 2: Kana-unique Top-K candidate list (ALWAYS preserves original src!)
    res.candidates.clear();
    std::unordered_set<std::string> seen_kana;
    auto add_cand = [&](const std::string& c) {
        if (static_cast<int>(res.candidates.size()) >= max_k) return;
        std::string k = romajiToKana(c);
        if (seen_kana.insert(std::move(k)).second) {
            res.candidates.push_back(c);
        }
    };
    if (res.auto_correct != src) add_cand(res.auto_correct);
    add_cand(std::string(src));

    if (static_cast<int>(res.candidates.size()) < max_k) {
        auto ranked = generateTopKWithProbs(
            src, probs, num_tags,
            0.58f, 0.42f, 0.72f,
            std::max(0.05f, params.two_axis_max_keep),
            std::min(0.32f, params.two_axis_min_top1),
            6, 0.12f, 0.88f, 0.10f
        );
        for (const auto& [cand, _p] : ranked) {
            if (static_cast<int>(res.candidates.size()) >= max_k) break;
            if (cand == src) continue;
            const int cand_bad = countBrokenRomajiChars(cand);
            if (cand_bad == 0 || (is_broken && cand_bad < src_bad)) {
                add_cand(cand);
            }
        }
    }
    return res;
}

} // namespace sumire_qwerty
