# Sumire QWERTY English & Romaji Typo Correction (`QwertyTypoModel`)

HF-native corpus pipeline, 6-gate automated QA suite, and on-device `KTV4` INT8 Transformer training for Sumire's QWERTY English & Romaji typo correction.

## Design Highlights
- **Zero local SSD pressure**: All corpus building streams directly on Colab High-RAM and batch-commits Zstd Parquet shards straight to Hugging Face (`KazumaNaka/sumire-qwerty-typo-corpus-v1`, private), deleting `/tmp` shards immediately.
- **Strictly Permissive Licenses ONLY (Zero CC-BY-SA / NC / ND)**:
  - English orthography whitelist: SCOWL size-70 (US/GB/CA, no AU — HPND/MIT-BSD) + Sumire manual words (CC0/MIT) — **zero `wordfreq` (CC-BY-SA) dependency** and **zero web misspelling contamination**.
  - Streaming corpora: `HuggingFaceFW/fineweb` (ODC-By 1.0), `HuggingFaceFW/fineweb-2` `jpn_Jpan` (ODC-By 1.0), `OpenAssistant/oasst2` (Apache-2.0), `llm-jp/oasst2-33k-ja` (Apache-2.0), SudachiDict core (Apache-2.0).
- **Scale**: 45M unique clean records (30M EN context-word pairs with online Zipf temperature caps + 15M JA bunsetsu/short-sentence readings) -> 200M+ effective dynamic-noise samples.
- **Sumire `KTV4` Pure-C++ ARM NEON compatible**: `<BOS_EN> <left_ctx> <SEP> <word>` and `<BOS_RO> <romaji>`, `char_vocab=48`, `tag_vocab=59`, `max_len=96`.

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
