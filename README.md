# Sumire QWERTY English & Romaji Typo Correction (`QwertyTypoModel`)

HF-native corpus pipeline, full-corpus 8-gate automated QA suite, atomic QA-before-publish HF uploader, and **independent English-only & Romaji-only `KTV4` INT8 Transformer models** for Sumire's pure-C++ ARM NEON engine (`kana_typo_neon.cpp`).

## Split Model Presets (`KTV4` v1 INT8, ARM NEON SDOT-aligned)
Both dedicated models share the single-source-of-truth `CHAR_VOCAB=48` / `TAG_VOCAB=59` vocabulary (Kotlin/C++ parity preserved) while specializing parameters, sequence lengths, `bos_id`, loss weights, thresholds, and decoder safety guards:

| Task | Preset | Architecture | `max_len` | `bos_id` | Output Binary | Params | INT8 Size |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **English (`en`)** | `en_v4_2mb` (default) | 5L, `d=192`, `H=6`, `d_ff=768` | `56` | `3` (`<BOS_EN>`) | `model_qwerty_en_v4_int8.bin` | 2,256,059 | **2.28 MB** |
| **Romaji (`ro`)** | `ro_v4_2mb` (default) | 5L, `d=192`, `H=6`, `d_ff=768` | `84` | `2` (`<BOS_RO>`) | `model_qwerty_ro_v4_int8.bin` | 2,261,435 | **2.30 MB** |
| English compact | `en_v4_1_8mb` | 4L, `d=192`, `H=6`, `d_ff=768` | `56` | `3` (`<BOS_EN>`) | `model_qwerty_en_v4_int8.bin` | 1,811,195 | 1.84 MB |
| Romaji compact | `ro_v4_1_8mb` | 4L, `d=192`, `H=6`, `d_ff=768` | `84` | `2` (`<BOS_RO>`) | `model_qwerty_ro_v4_int8.bin` | 1,816,571 | 1.86 MB |
| Unified (legacy) | `unified_v4_5mb` | 6L, `d=256`, `H=8`, `d_ff=1024` | `96` | `2` (`<BOS_RO>`) | `model_qwerty_v4_int8.bin` | 4,791,099 | 4.79 MB |

- **Combined footprint (`en_v4_2mb` + `ro_v4_2mb`)**: **4.58 MB** (smaller than the single unified 4.79 MB model and the existing Flick 4.79 MB model, with ~2x faster single-inference FLOPs per model).
- **Input format**:
  - English (`en`): `[<BOS_EN>, *left_ctx(<=16), <SEP>, *active_word(<=32)]`
  - Romaji (`ro`): `[<BOS_RO>, *raw_romaji(<=80)]` (decoder strictly masks out `$REPLACE_'` and `$APPEND_'`)

## Colab GPU Training Notebooks
- **English-only (`en_v4_2mb`)**: `notebooks/train_sumire_qwerty_en_colab.ipynb`
- **Romaji-only (`ro_v4_2mb`)**: `notebooks/train_sumire_qwerty_ro_colab.ipynb`
- **Switchable (`en`/`ro`/`unified`)**: `notebooks/train_sumire_qwerty_model_colab.ipynb`
- **Corpus builder**: `notebooks/build_sumire_qwerty_corpus_colab.ipynb`

## Design Highlights
- **Zero local SSD pressure & Atomic QA-Before-Publish**: Corpus building streams directly on Colab High-RAM, runs **100% full-corpus 8-Gate QA**, and publishes atomically to `KazumaNaka/sumire-qwerty-typo-corpus-v1` with `MANIFEST.json` SHA-256 checksums.
- **Strictly Permissive Licenses ONLY (Zero CC-BY-SA / NC / ND)**: SCOWL size-70 + Sumire manual words + `HuggingFaceFW/fineweb` / `fineweb-2` / `OpenAssistant/oasst2` / `llm-jp/oasst2-33k-ja` / `llm-jp/magpie-sft-v1.0` / SudachiDict core.
- **Real-World & Official Evaluation Gate (Zero Tuning on Held-Out Splits)**:
  - Model selection & joint 2-axis decoder calibration (`decoder_params_en` / `decoder_params_ro`: `tau`, `max_keep_prob`, `del_tau`, `two_axis_max_keep`, `two_axis_min_top1`) run **strictly on internal `val_en` / `val_ro` ONLY**.
  - **Production `v1_15m` Scale & Upgrades**: `--mode medium` (`10M EN + 5M RO = 33x Pilot`, prefix `v1_15m`), `--save-every-steps` mid-epoch Drive resume (`_SkipBatchSampler`), RO `nnn -> nn` omission ban (fixes `nni -> nnni`), balanced `del_tau` ceiling (`EN <= 0.84`, `RO <= 0.86`) & `delete_w` (`EN 1.8`, `RO 1.7`), sinusoidal `pos_emb` initialization, dynamic long RO concatenation up to 80 chars, zero doubled-vowel/sokuon bounce deletions on RO, boosted `$APPEND_*` omission & diversified 2-edit pairs, EN contraction apostrophe-drop/stem-prefix protection (3x contraction upsampling), decoupled AdamW weight decay + Model EMA, Apple MPS `non_blocking` UAF fix, and stratified 60-sample `KTV4` INT8 evaluation.
  - English held-out: **Gold EN 300**, **Clean/Prefix Safety**, **JFLEG test**, and **sealed real smartphone EN keystrokes** (`KazumaNaka/sumire-qwerty-typo-clean-v2/real_keystrokes/test_sealed.parquet`).
  - Romaji held-out: **Gold RO 300 (Romaji + Kana equivalence)**, **Clean/Prefix/3-style Safety**, and optional official **AJIMEE v1 / AJIMEE v2 (overall, dev, test) / Anthy**.

## Usage
```bash
# Local unit & BF16 / KTV4 INT8 parity / WeakRef memory-leak verification
python3 scripts/verify_local_unit.py
python3 scripts/verify_train_unit.py

# Train English-only (~2.28 MB INT8)
python3 scripts/train_qwerty_typo.py --task en --preset en_v4_2mb --corpus-prefix pilot --out-dir out_en

# Train Romaji-only (~2.30 MB INT8)
python3 scripts/train_qwerty_typo.py --task ro --preset ro_v4_2mb --corpus-prefix pilot --out-dir out_ro

# Evaluate an exported KTV4 INT8 binary (auto-detects en/ro from KTV4 header!)
python3 scripts/eval_qwerty_typo.py --ktv4-bin out_en/model_qwerty_en_v4_int8.bin
python3 scripts/eval_qwerty_typo.py --ktv4-bin out_ro/model_qwerty_ro_v4_int8.bin --ajimee-v2-dir /path/to/official_ajimee_v2 --anthy-jsonl /path/to/anthy.jsonl
```
