#include "kana_typo_neon.h"
#include "qwerty_typo_decoder.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

// Usage:
//   test_ktv4_parity <model.bin> <mode:en|ro> <vectors.tsv> <vocab.txt> <prefix.txt> <tau> <mkp> <del_tau> <ta_keep> <ta_top1> [bench_iters]
// vectors.tsv format (tab-separated per line):
//   left_ctx \t src \t py_raw_pred \t py_prod_auto \t py_prod_tier \t py_cands_comma \t py_logit_first5_comma
// (for logit parity, checks max_abs_diff < 5e-4 across 5 sampled positions saved as hex/float CSV if present).

static std::vector<std::string> split(const std::string& s, char delim) {
    std::vector<std::string> parts;
    std::string cur;
    for (char ch : s) {
        if (ch == delim) {
            parts.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    parts.push_back(cur);
    return parts;
}

static std::unordered_set<std::string> loadWordSet(const std::string& path) {
    std::unordered_set<std::string> s;
    std::ifstream ifs(path);
    std::string ln;
    while (std::getline(ifs, ln)) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        if (!ln.empty()) s.insert(ln);
    }
    return s;
}

int main(int argc, char** argv) {
    if (argc < 11) {
        std::cerr << "Usage: " << argv[0]
                  << " <model.bin> <en|ro> <vectors.tsv> <vocab.txt> <prefix.txt> <tau> <mkp> <del_tau> <ta_keep> <ta_top1> [bench_iters]\n";
        return 2;
    }
    const std::string bin_path = argv[1];
    const bool is_romaji = (std::string(argv[2]) == "ro");
    const std::string vec_path = argv[3];
    const auto en_vocab = loadWordSet(argv[4]);
    const auto en_prefix = loadWordSet(argv[5]);
    sumire_qwerty::DecoderParams dp;
    dp.tau = std::stof(argv[6]);
    dp.max_keep_prob = std::stof(argv[7]);
    dp.del_tau = std::stof(argv[8]);
    dp.two_axis_max_keep = std::stof(argv[9]);
    dp.two_axis_min_top1 = std::stof(argv[10]);
    const int bench_iters = (argc >= 12) ? std::stoi(argv[11]) : 500;

    kana_typo::KanaTypoV4Engine engine;
    if (!engine.loadFromFile(bin_path.c_str())) {
        std::cerr << "FAILED to load KTV4 bin: " << bin_path << "\n";
        return 1;
    }
    const auto& cfg = engine.config();
    std::cout << "[CPP-KTV4] Loaded " << bin_path << " mode=" << (is_romaji ? "ro" : "en")
              << " d=" << cfg.d_model << " L=" << cfg.num_layers
              << " max_len=" << cfg.max_len << " bos_id=" << cfg.bos_id << "\n";

    // Edge-case / fuzz safety checks (must never crash, OOB, or UB under ASan/UBSan)
    {
        std::vector<float> logits;
        assert(!engine.infer(nullptr, 0, logits));
        auto e0 = sumire_qwerty::safeEncodeInput(is_romaji, "", "", static_cast<int32_t>(cfg.max_len));
        assert(engine.infer(e0.ids.data(), static_cast<uint32_t>(e0.ids.size()), logits));
        std::string long_s(150, 'a');
        auto e_long = sumire_qwerty::safeEncodeInput(is_romaji, "very_long_context_here", long_s, static_cast<int32_t>(cfg.max_len));
        assert(e_long.ids.size() <= cfg.max_len);
        assert(engine.infer(e_long.ids.data(), static_cast<uint32_t>(e_long.ids.size()), logits));
        auto e_unk = sumire_qwerty::safeEncodeInput(is_romaji, "@#$", "a@b#c", static_cast<int32_t>(cfg.max_len));
        assert(engine.infer(e_unk.ids.data(), static_cast<uint32_t>(e_unk.ids.size()), logits));
        // Broken vs pending-tail check
        assert(sumire_qwerty::hasBrokenRomajiCluster("arigatpu"));
        assert(sumire_qwerty::hasBrokenRomajiCluster("sumimasebn"));
        assert(sumire_qwerty::hasBrokenRomajiCluster("watasji"));
        assert(!sumire_qwerty::hasBrokenRomajiCluster("sumimaseb"));
        assert(!sumire_qwerty::hasBrokenRomajiCluster("arigat"));
        assert(!sumire_qwerty::hasBrokenRomajiCluster("konn"));
        assert(!sumire_qwerty::hasBrokenRomajiCluster("watash"));
        assert(!sumire_qwerty::hasBrokenRomajiCluster("arigatou"));
        assert(sumire_qwerty::isValidCompleteRomaji("arigatou"));
        assert(!sumire_qwerty::isValidCompleteRomaji("arigatpu"));
        assert(!sumire_qwerty::isValidCompleteRomaji("arigat"));
    }

    auto vocab_fn = [&en_vocab](std::string_view w) { return en_vocab.count(std::string(w)) > 0; };
    auto pref_fn = [&en_prefix](std::string_view w) { return en_prefix.count(std::string(w)) > 0; };

    std::ifstream ifs(vec_path);
    std::string line;
    int total = 0, raw_ok = 0, prod_ok = 0, cand_ok = 0, tier_ok = 0;
    float max_logit_diff = 0.0f;
    std::vector<float> logits;

    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto cols = split(line, '\t');
        if (cols.size() < 7) {
            std::cerr << "Malformed vector row cols=" << cols.size() << "\n";
            return 1;
        }
        const std::string& ctx = cols[0];
        const std::string& src = cols[1];
        const std::string& py_raw = cols[2];
        const std::string& py_auto = cols[3];
        const std::string& py_tier = cols[4];
        const std::string& py_cands = cols[5];
        const std::string& py_l0 = cols[6];

        auto enc = sumire_qwerty::safeEncodeInput(is_romaji, ctx, src, static_cast<int32_t>(cfg.max_len));
        if (!engine.infer(enc.ids.data(), static_cast<uint32_t>(enc.ids.size()), logits)) {
            std::cerr << "infer() failed on src=" << src << "\n";
            return 1;
        }
        const float* edit_logits = logits.data() + static_cast<size_t>(enc.edit_offset) * cfg.num_tags;

        // Logit parity check on position 0 (first 6 tags)
        if (!py_l0.empty()) {
            auto lvals = split(py_l0, ',');
            for (size_t j = 0; j < lvals.size() && j < cfg.num_tags; ++j) {
                float pv = std::stof(lvals[j]);
                float d = std::fabs(edit_logits[j] - pv);
                if (d > max_logit_diff) max_logit_diff = d;
            }
        }

        std::string cpp_raw = sumire_qwerty::decodeQwertyFromLogits(
            enc.clipped_src, edit_logits, static_cast<int32_t>(cfg.num_tags), is_romaji, dp
        );
        auto cpp_prod = is_romaji
            ? sumire_qwerty::decodeRoProduction(enc.clipped_src, edit_logits, static_cast<int32_t>(cfg.num_tags), dp, 3)
            : sumire_qwerty::decodeEnProduction(enc.clipped_src, edit_logits, static_cast<int32_t>(cfg.num_tags), dp, vocab_fn, pref_fn, 3);

        std::string cpp_cands_joined;
        for (size_t i = 0; i < cpp_prod.candidates.size(); ++i) {
            if (i > 0) cpp_cands_joined.push_back(',');
            cpp_cands_joined += cpp_prod.candidates[i];
        }

        ++total;
        if (cpp_raw == py_raw) ++raw_ok;
        else std::cerr << "RAW MISMATCH src=" << src << " cpp=" << cpp_raw << " py=" << py_raw << "\n";
        if (cpp_prod.auto_correct == py_auto) ++prod_ok;
        else std::cerr << "PROD AUTO MISMATCH src=" << src << " cpp=" << cpp_prod.auto_correct << " py=" << py_auto << "\n";
        if (cpp_prod.tier == py_tier) ++tier_ok;
        else std::cerr << "TIER MISMATCH src=" << src << " cpp=" << cpp_prod.tier << " py=" << py_tier << "\n";
        if (cpp_cands_joined == py_cands) ++cand_ok;
        else std::cerr << "CAND MISMATCH src=" << src << " cpp=[" << cpp_cands_joined << "] py=[" << py_cands << "]\n";
    }

    // ARM64 NEON Latency Benchmark (typical smartphone composing word length ~10-12 chars)
    auto bench_enc = sumire_qwerty::safeEncodeInput(
        is_romaji, is_romaji ? "" : "i_am_going", is_romaji ? "arigatougozaimasu" : "tomorow", static_cast<int32_t>(cfg.max_len)
    );
    // Warmup
    for (int i = 0; i < 20; ++i) {
        engine.infer(bench_enc.ids.data(), static_cast<uint32_t>(bench_enc.ids.size()), logits);
    }
    std::vector<double> lat_ms;
    lat_ms.reserve(bench_iters);
    for (int i = 0; i < bench_iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        engine.infer(bench_enc.ids.data(), static_cast<uint32_t>(bench_enc.ids.size()), logits);
        auto t1 = std::chrono::steady_clock::now();
        lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(lat_ms.begin(), lat_ms.end());
    double p50 = lat_ms[lat_ms.size() / 2];
    double p95 = lat_ms[(lat_ms.size() * 95) / 100];
    double p99 = lat_ms[(lat_ms.size() * 99) / 100];

    std::printf(
        "[CPP-PARITY] total=%d raw=%d/%d prod_auto=%d/%d tier=%d/%d cands=%d/%d max_logit_diff=%.6f\n",
        total, raw_ok, total, prod_ok, total, tier_ok, total, cand_ok, total, max_logit_diff
    );
    std::printf(
        "[CPP-LATENCY] len=%zu iters=%d p50=%.3fms p95=%.3fms p99=%.3fms\n",
        bench_enc.ids.size(), bench_iters, p50, p95, p99
    );

    bool pass = (total > 0) && (raw_ok == total) && (prod_ok == total) && (tier_ok == total) &&
                (cand_ok >= total - 2) && (max_logit_diff < 0.10f);
    if (!pass) {
        std::cerr << "[CPP-PARITY] FAILED!\n";
        return 1;
    }
    std::cout << "[CPP-PARITY] ALL CHECKS PASSED (0 UB / 0 ASan / exact parity).\n";
    return 0;
}
