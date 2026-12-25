# Sumire QWERTY English & Romaji Typo Correction (`QwertyTypoModel`)

HF-native corpus pipeline, full-corpus 8-gate automated QA suite, atomic QA-before-publish HF uploader, and on-device `KTV4` INT8 Transformer training for Sumire's QWERTY English & Romaji typo correction.

## Design Highlights
- **Zero local SSD pressure & Atomic QA-Before-Publish**: All corpus building streams directly on Colab High-RAM, stages shards locally (`/tmp` for `smoke`/`pilot`) or under `_staging/<run_id>/` (`full`), runs **100% full-corpus 8-Gate QA** (completeness, integrity, Zipf balance, dynamic round-trip, 50-case Kotlin parity, global zero-dup/zero-leak incl. ALL 300 Gold EN + ALL 300 Gold RO + post-dropout generated eval overlap, and conflict/ambiguity), and publishes atomically to HF (`KazumaNaka/sumire-qwerty-typo-corpus-v1`, private) with `MANIFEST.json` SHA-256 checksums **ONLY if all 8 gates PASS**. Existing prefixes fail fast unless `--overwrite` is passed (which atomically replaces obsolete shards).
- **Strictly Permissive Licenses ONLY (Zero CC-BY-SA / NC / ND)**:
  - English orthography whitelist: SCOWL size-70 (US/GB/CA, no AU — HPND/MIT-BSD) + Sumire manual words (CC0/MIT) — **zero `wordfreq` (CC-BY-SA) dependency** and **zero web misspelling contamination**.
  - Streaming corpora: `HuggingFaceFW/fineweb` (ODC-By 1.0), `HuggingFaceFW/fineweb-2` `jpn_Jpan` (ODC-By 1.0), `OpenAssistant/oasst2` (Apache-2.0), `llm-jp/oasst2-33k-ja` (Apache-2.0), `llm-jp/magpie-sft-v1.0` (MIT), SudachiDict core (Apache-2.0).
- **Scale**: 45M unique clean records (30M EN context-word pairs with online Zipf temperature caps + 15M JA bunsetsu/short-sentence readings) -> 200M+ effective dynamic-noise samples.
- **Sumire `KTV4` Pure-C++ ARM NEON compatible**: `<BOS_EN> <left_ctx> <SEP> <word>` and `<BOS_RO> <romaji>`, `char_vocab=48`, `tag_vocab=59`, `max_len=96`.
- **Real-World Evaluation Gate (Required Before Shipping)**: Synthetic QA verifies corpus hygiene and zero eval leak, NOT real-world smartphone typing generalization. Every trained checkpoint must be evaluated on real human typo benchmarks (**GitHub Typo / Aalto 37k / JFLEG / JWTD v2 test**), official Japanese IME benchmarks (**AJIMEE v1/v2 & Anthy**), and **real Sumire mobile QWERTY keylogs** (`--external-eval-en` / `--external-eval-ro` supported by `build_hf_corpus.py` for zero-leak exclusion).

## Usage
```bash
# Local unit & 20k dynamic-noise stress verification
python3 scripts/verify_local_unit.py

# Pilot 1% build (300k EN + 150k RO -> HF `pilot/` prefix)
python3 scripts/build_hf_corpus.py --mode pilot --hf-repo KazumaNaka/sumire-qwerty-typo-corpus-v1

# Stream-audit built HF shards (zero SSD bloat)
python3 scripts/audit_hf_corpus.py --hf-repo KazumaNaka/sumire-qwerty-typo-corpus-v1 --path-prefix pilot

# Full 45M build (30M EN + 15M RO -> HF `v1/` prefix)
python3 scripts/build_hf_corpus.py --mode full --hf-repo KazumaNaka/sumire-qwerty-typo-corpus-v1
```
