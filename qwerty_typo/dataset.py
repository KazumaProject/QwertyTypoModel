"""HF-native corpus loader, Round-12 noise dynamic training dataset, length-bucket sampler,
and deterministic internal Val builder for Sumire QWERTY English & Romaji Typo Correction.

Zero local SSD bloat: downloads shards into a temporary staging dir, strictly verifies
`MANIFEST.json` SHA-256 + `qa_all_passed == True`, enforces input-level `EvalLeakGuard`
on all 300 Gold EN + 300 Gold RO + Val rows, and supports clean deletion on exit.
"""

from __future__ import annotations

import difflib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler

from .gold_benchmark import build_gold_en_300, build_gold_ro_300
from .leak_guard import EvalLeakGuard, build_eval_leak_guard
from .model import safe_encode_input
from .noise import (
    NoisySample,
    build_en_prefix_and_ambiguity_sets,
    generate_en_sample,
    generate_ro_sample,
    is_en_real_word_overcorrection,
    simulate_qwerty_spatial_features,
)
from .qa import HIRAGANA_AND_LONG, is_valid_sha256_hex, verify_manifest_entry
from .resources import (
    UNAMBIGUOUS_CONTRACTION_DROPS,
    load_en_clean_lexicon,
    load_ja_common_words,
)
from .romaji import kana_to_romaji, romaji_to_kana
from .vocab import (
    CHAR_TO_ID,
    KEEP_TAG,
    MAX_RO_INPUT_LEN,
    MAX_SEQ_LEN,
    PAD_TOKEN,
    TAG_TO_ID,
    VALID_TASKS,
    apply_qwerty_tags,
    decompose_to_passes,
    is_valid_en_word,
    normalize_en_left_context,
)


@dataclass
class CorpusSplitData:
    en_rows: list[tuple[str, str, bool]]  # (left_ctx, word, is_guard)
    ro_rows: list[Any]       # (left_ctx_kana, kana, is_guard) or legacy (kana, is_guard)
    val_en_rows: list[dict[str, Any]]
    val_ro_rows: list[dict[str, Any]]
    gold_en: list[dict[str, Any]]
    gold_ro: list[dict[str, Any]]
    clean_en_vocab: frozenset[str]
    en_prefix_set: frozenset[str]
    ambig_ctx_free_typos: frozenset[str]
    high_freq_kana: frozenset[str]
    ja_valid_words: frozenset[str]
    train_leak_guard: EvalLeakGuard
    manifest: dict[str, Any]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_corpus_split(
    *,
    task: str = "unified",
    hf_repo: str = "KazumaNaka/sumire-qwerty-typo-corpus-v1",
    path_prefix: str = "pilot",
    staging_dir: Path,
    local_corpus_dir: Optional[Path] = None,
    max_en_rows: int = 0,
    max_ro_rows: int = 0,
    max_val_rows: int = 0,
    token: Optional[str] = None,
) -> CorpusSplitData:
    """Load verified corpus split either from Hugging Face Hub or a local dry-run directory.

    Enforces `MANIFEST.json` SHA-256 verification and `qa_all_passed == True`.
    When `task` is `"en"` or `"ro"`, only the required task shards and eval files are fetched/loaded.
    """
    if task not in VALID_TASKS:
        raise ValueError(f"Invalid task {task!r}; expected one of {VALID_TASKS}")
    need_en = task in ("en", "unified")
    need_ro = task in ("ro", "unified")

    staging_dir = Path(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    prefix = path_prefix.strip("/")
    pfx = f"{prefix}/" if prefix else ""

    manifest: dict[str, Any] = {}
    en_shard_paths: list[Path] = []
    ro_shard_paths: list[Path] = []
    val_en_path: Optional[Path] = None
    val_ro_path: Optional[Path] = None
    gold_en_path: Optional[Path] = None
    gold_ro_path: Optional[Path] = None

    checksum_failures: list[str] = []
    verified_files: set[str] = set()

    if local_corpus_dir is not None:
        base = Path(local_corpus_dir)
        if (base / prefix).is_dir() and prefix:
            base = base / prefix
        manifest_path = base / "MANIFEST.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing MANIFEST.json in local corpus dir: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("qa_all_passed") is not True:
            raise RuntimeError(f"Refusing to train on corpus with qa_all_passed={manifest.get('qa_all_passed')}")
        manifest_files = manifest.get("files", {})
        for rel, meta in sorted(manifest_files.items()):
            if not need_en and (rel.startswith("en_train/") or rel in ("eval/val_en.parquet", "eval/gold_en_300.jsonl")):
                continue
            if not need_ro and (rel.startswith("ro_train/") or rel in ("eval/val_ro.parquet", "eval/gold_ro_300.jsonl")):
                continue
            if not isinstance(meta, dict) or not is_valid_sha256_hex(meta.get("sha256")):
                checksum_failures.append(f"{rel}:missing_or_invalid_sha256")
                continue
            lp = base / rel
            if not lp.is_file():
                checksum_failures.append(f"{rel}:missing_file")
                continue
            verify_manifest_entry(rel, lp, manifest_files, checksum_failures, verified_files)
        if checksum_failures:
            raise RuntimeError(f"MANIFEST verification failed: {checksum_failures[:5]}")
        if need_en:
            en_shard_paths = sorted((base / "en_train").glob("*.parquet"))
            val_en_path = base / "eval" / "val_en.parquet"
            if (base / "eval" / "gold_en_300.jsonl").is_file():
                gold_en_path = base / "eval" / "gold_en_300.jsonl"
        if need_ro:
            ro_shard_paths = sorted((base / "ro_train").glob("*.parquet"))
            val_ro_path = base / "eval" / "val_ro.parquet"
            if (base / "eval" / "gold_ro_300.jsonl").is_file():
                gold_ro_path = base / "eval" / "gold_ro_300.jsonl"
    else:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi(token=token)
        all_files = sorted(api.list_repo_files(repo_id=hf_repo, repo_type="dataset"))
        files_set = set(all_files)
        manifest_remote = f"{pfx}MANIFEST.json"
        if manifest_remote not in files_set:
            raise FileNotFoundError(f"Required {manifest_remote} not found on {hf_repo}")

        manifest_local = Path(
            hf_hub_download(
                repo_id=hf_repo,
                repo_type="dataset",
                filename=manifest_remote,
                local_dir=str(staging_dir),
                token=token,
            )
        )
        manifest = json.loads(manifest_local.read_text(encoding="utf-8"))
        if manifest.get("qa_all_passed") is not True:
            raise RuntimeError(f"Refusing to train on corpus with qa_all_passed={manifest.get('qa_all_passed')}")
        manifest_files = manifest.get("files", {})

        def _fetch_verified(rel: str) -> Path:
            meta = manifest_files.get(rel)
            if not isinstance(meta, dict) or not is_valid_sha256_hex(meta.get("sha256")):
                raise RuntimeError(f"Invalid or missing sha256 in MANIFEST.json for {rel}")
            lp = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    repo_type="dataset",
                    filename=f"{pfx}{rel}",
                    local_dir=str(staging_dir),
                    token=token,
                )
            )
            verify_manifest_entry(rel, lp, manifest_files, checksum_failures, verified_files)
            if checksum_failures:
                raise RuntimeError(f"SHA-256 checksum mismatch for {rel}: {checksum_failures}")
            return lp

        if need_en:
            en_rels = sorted(r for r in manifest_files if r.startswith("en_train/") and r.endswith(".parquet"))
            en_shard_paths = [_fetch_verified(r) for r in en_rels]
            val_en_path = _fetch_verified("eval/val_en.parquet")
            if "eval/gold_en_300.jsonl" in manifest_files:
                gold_en_path = _fetch_verified("eval/gold_en_300.jsonl")
        if need_ro:
            ro_rels = sorted(r for r in manifest_files if r.startswith("ro_train/") and r.endswith(".parquet"))
            ro_shard_paths = [_fetch_verified(r) for r in ro_rels]
            val_ro_path = _fetch_verified("eval/val_ro.parquet")
            if "eval/gold_ro_300.jsonl" in manifest_files:
                gold_ro_path = _fetch_verified("eval/gold_ro_300.jsonl")

    en_rows: list[tuple[str, str, bool]] = []
    en_word_counts: Counter[str] = Counter()
    if need_en:
        for sp in en_shard_paths:
            tbl = pq.read_table(sp, columns=["left_ctx", "word", "is_guard"])
            ctxs = tbl["left_ctx"].to_pylist()
            words = tbl["word"].to_pylist()
            guards = tbl["is_guard"].to_pylist()
            for ctx, w, g in zip(ctxs, words, guards):
                en_rows.append((ctx or "", w, bool(g)))
                en_word_counts[w] += 1
                if max_en_rows > 0 and len(en_rows) >= max_en_rows:
                    break
            del tbl, ctxs, words, guards
            if max_en_rows > 0 and len(en_rows) >= max_en_rows:
                break

    ro_rows: list[tuple[str, str, bool]] = []
    ro_kana_counts: Counter[str] = Counter()
    if need_ro:
        for sp in ro_shard_paths:
            schema_names = set(pq.read_schema(sp).names)
            cols_to_read = ["kana", "is_guard"] + (["left_ctx_kana"] if "left_ctx_kana" in schema_names else [])
            tbl = pq.read_table(sp, columns=cols_to_read)
            kanas = tbl["kana"].to_pylist()
            guards = tbl["is_guard"].to_pylist()
            left_ctxs = tbl["left_ctx_kana"].to_pylist() if "left_ctx_kana" in schema_names else [""] * len(kanas)
            for lck, k, g in zip(left_ctxs, kanas, guards):
                ro_rows.append((str(lck or ""), k, bool(g)))
                if len(k) <= 6:
                    ro_kana_counts[k] += 1
                if max_ro_rows > 0 and len(ro_rows) >= max_ro_rows:
                    break
            del tbl, kanas, guards, left_ctxs
            if max_ro_rows > 0 and len(ro_rows) >= max_ro_rows:
                break

    val_en_rows = pq.read_table(val_en_path).to_pylist() if (need_en and val_en_path is not None) else []
    val_ro_rows = pq.read_table(val_ro_path).to_pylist() if (need_ro and val_ro_path is not None) else []
    if max_val_rows > 0:
        val_en_rows = val_en_rows[:max_val_rows]
        val_ro_rows = val_ro_rows[:max_val_rows]

    gold_en = (_load_jsonl(gold_en_path) if gold_en_path is not None else build_gold_en_300()) if need_en else []
    gold_ro = (_load_jsonl(gold_ro_path) if gold_ro_path is not None else build_gold_ro_300()) if need_ro else []

    if need_en:
        clean_en_vocab, _, _ = load_en_clean_lexicon()
        en_prefix_set, ambig_ctx_free_typos = build_en_prefix_and_ambiguity_sets(en_word_counts, top_k=30_000)
    else:
        clean_en_vocab = frozenset()
        en_prefix_set = frozenset()
        ambig_ctx_free_typos = frozenset()

    if need_ro:
        high_freq_kana = frozenset(k for k, _ in ro_kana_counts.most_common(12_000))
        ja_valid_words = load_ja_common_words() | high_freq_kana
    else:
        high_freq_kana = frozenset()
        ja_valid_words = frozenset()

    # LeakGuard respects MANIFEST leak_policy ("external" keeps everyday words learnable
    # while strictly isolating Val + external/sealed test splits; "strict_gold" preserves legacy Gold exclusion).
    leak_policy = str(manifest.get("leak_policy", "strict_gold"))
    exclude_gold = leak_policy == "strict_gold"
    ext_en_texts: list[str] = []
    ext_ro_kana: list[str] = []
    if leak_policy == "external" and local_corpus_dir is None:
        try:
            from huggingface_hub import hf_hub_download
            re_hira = re.compile(r"[ぁ-ゖァ-ヶー]{6,}")
            kata_to_hira = str.maketrans({chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)})
            if need_en:
                p_jf = hf_hub_download("jhu-clsp/jfleg", repo_type="dataset", filename="data/test-00000-of-00001.parquet", local_dir=str(staging_dir))
                tbl = pq.read_table(p_jf)
                ext_en_texts.extend(str(s) for s in tbl["sentence"].to_pylist() if s)
                for cs in tbl["corrections"].to_pylist():
                    if isinstance(cs, list):
                        ext_en_texts.extend(str(c) for c in cs if c)
                p_rk = hf_hub_download("KazumaNaka/sumire-qwerty-typo-clean-v2", repo_type="dataset", filename="real_keystrokes/test_sealed.parquet", local_dir=str(staging_dir), token=token)
                trk = pq.read_table(p_rk, columns=["src", "tgt"])
                ext_en_texts.extend(str(s) for s in trk["src"].to_pylist() if s)
                ext_en_texts.extend(str(t) for t in trk["tgt"].to_pylist() if t)
                p_c2 = hf_hub_download("KazumaNaka/sumire-qwerty-typo-clean-v2", repo_type="dataset", filename="data/test_sealed/part-00000.parquet", local_dir=str(staging_dir), token=token)
                tc2 = pq.read_table(p_c2, columns=["text", "lang"])
                ext_en_texts.extend(str(txt) for txt, lang in zip(tc2["text"].to_pylist(), tc2["lang"].to_pylist()) if txt and lang == "en")
            if need_ro:
                p_jw = hf_hub_download("hpprc/JWTDv2", repo_type="dataset", filename="data/test-00000-of-00001.parquet", local_dir=str(staging_dir))
                tjw = pq.read_table(p_jw, columns=["pre_text", "post_text"])
                for col in ("pre_text", "post_text"):
                    for raw_t in tjw[col].to_pylist():
                        if raw_t:
                            for run in re_hira.findall(str(raw_t).translate(kata_to_hira)):
                                if all(ch in HIRAGANA_AND_LONG for ch in run):
                                    ext_ro_kana.append(run)
                p_c2 = hf_hub_download("KazumaNaka/sumire-qwerty-typo-clean-v2", repo_type="dataset", filename="data/test_sealed/part-00000.parquet", local_dir=str(staging_dir), token=token)
                tc2 = pq.read_table(p_c2, columns=["text", "lang"])
                for txt, lang in zip(tc2["text"].to_pylist(), tc2["lang"].to_pylist()):
                    if txt and lang == "ja":
                        ts = str(txt)
                        for run in re_hira.findall(ts.translate(kata_to_hira)):
                            if all(ch in HIRAGANA_AND_LONG for ch in run):
                                ext_ro_kana.append(run)
                        if ts.isascii() and ts.isalpha() and len(ts) >= 3:
                            rk = romaji_to_kana(ts.lower())
                            if len(rk) >= 6 and all(ch in HIRAGANA_AND_LONG for ch in rk):
                                ext_ro_kana.append(rk)
        except Exception as exc:
            raise RuntimeError(f"Failed to load external eval sets for leak_policy=external: {exc}") from exc

    ro_val_ctx = bool(manifest.get("ro_context_dedup", manifest.get("mode") in ("ro_v3", "ro_v3_smoke", "v3", "v3_smoke")))
    train_leak_guard = build_eval_leak_guard(
        gold_en=gold_en,
        gold_ro=gold_ro,
        val_en_rows=val_en_rows,
        val_ro_rows=val_ro_rows,
        external_en_texts=ext_en_texts,
        external_ro_kana=ext_ro_kana,
        exclude_gold=exclude_gold,
        ro_val_context_pairs=ro_val_ctx,
    )

    return CorpusSplitData(
        en_rows=en_rows,
        ro_rows=ro_rows,
        val_en_rows=val_en_rows,
        val_ro_rows=val_ro_rows,
        gold_en=gold_en,
        gold_ro=gold_ro,
        clean_en_vocab=clean_en_vocab,
        en_prefix_set=en_prefix_set,
        ambig_ctx_free_typos=ambig_ctx_free_typos,
        high_freq_kana=high_freq_kana,
        ja_valid_words=ja_valid_words,
        train_leak_guard=train_leak_guard,
        manifest=manifest,
    )


_RE_EN_TOK_RK = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")


def load_real_en_keystroke_train_samples(
    *,
    hf_repo: str = "KazumaNaka/sumire-qwerty-typo-clean-v2",
    clean_en_vocab: frozenset[str],
    leak_guard: EvalLeakGuard,
    staging_dir: Path,
    token: Optional[str] = None,
) -> list[NoisySample]:
    """Load real human phone/desktop keystroke word samples from `real_keystrokes/train.parquet`.

    Strictly verifies participant disjointness against `real_keystrokes/test_sealed.parquet`
    (`train_users & test_users == set()`) and blocks any real-word overcorrection or leak-guard match.
    """
    from huggingface_hub import hf_hub_download

    p_tr = hf_hub_download(hf_repo, repo_type="dataset", filename="real_keystrokes/train.parquet", local_dir=str(staging_dir), token=token)
    p_te = hf_hub_download(hf_repo, repo_type="dataset", filename="real_keystrokes/test_sealed.parquet", local_dir=str(staging_dir), token=token)
    tr_rows = pq.read_table(p_tr).to_pylist()
    te_rows = pq.read_table(p_te, columns=["participant_uid"]).to_pylist()
    tr_users = {str(r.get("participant_uid") or "") for r in tr_rows}
    te_users = {str(r.get("participant_uid") or "") for r in te_rows}
    overlap = tr_users & te_users
    if overlap:
        raise RuntimeError(f"Participant leak between real_keystrokes train and test_sealed: {sorted(overlap)[:5]}")

    samples: list[NoisySample] = []
    for r in tr_rows:
        if str(r.get("split") or "") != "train":
            continue
        src_toks = [m.group(0).lower() for m in _RE_EN_TOK_RK.finditer(str(r.get("src") or ""))]
        tgt_toks = [m.group(0).lower() for m in _RE_EN_TOK_RK.finditer(str(r.get("tgt") or ""))]
        sm = difflib.SequenceMatcher(a=src_toks, b=tgt_toks)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "replace" and (i2 - i1) == (j2 - j1):
                for off in range(i2 - i1):
                    sw = src_toks[i1 + off]
                    tw = tgt_toks[j1 + off]
                    if sw == tw or len(sw) < 3 or not (is_valid_en_word(sw) and is_valid_en_word(tw)):
                        continue
                    if tw not in clean_en_vocab or is_en_real_word_overcorrection("", sw, tw, clean_en_vocab):
                        continue
                    passes = decompose_to_passes(sw, tw, max_passes=2)
                    if not passes:
                        continue
                    ctx = normalize_en_left_context(" ".join(src_toks[: i1 + off]))
                    if any(is_en_real_word_overcorrection(ctx, ps, pt, clean_en_vocab) for ps, pt, _ in passes):
                        continue
                    if any(leak_guard.is_en_sample_leaked(ctx, ps, pt) for ps, pt, _ in passes):
                        continue
                    for ps, pt, ptags in passes:
                        samples.append(NoisySample(src=ps, tgt=pt, tags=ptags, category="real_keystroke_en", left_ctx=ctx, mode="en"))
            elif tag == "equal":
                for k in range(i1, i2):
                    w = src_toks[k]
                    if w in clean_en_vocab and len(w) >= 3:
                        ctx = normalize_en_left_context(" ".join(src_toks[:k]))
                        if not leak_guard.is_en_sample_leaked(ctx, w, w):
                            samples.append(NoisySample(src=w, tgt=w, tags=["$KEEP"] * (len(w) + 1), category="real_keystroke_clean", left_ctx=ctx, mode="en"))
    return samples


def _unpack_ro_row(row: Any) -> tuple[str, str, bool]:
    if len(row) == 3:
        return str(row[0] or ""), str(row[1]), bool(row[2])
    return "", str(row[0]), bool(row[1])


class DynamicQwertyTrainDataset(Dataset):
    """Online Round-12 dynamic-noise training dataset for EN-only, RO-only, RO v5 spatial, or unified QWERTY models."""

    def __init__(
        self,
        data: CorpusSplitData,
        *,
        task: str = "unified",
        max_len: int = MAX_SEQ_LEN,
        ro_repeat: int = 2,
        ro_long_concat_prob: float = 0.10,
        en_contraction_repeat: int = 3,
        context_dropout_prob: float = 0.35,
        enable_en_v5_spatial: bool = False,
        enable_ro_v5_spatial: bool = False,
        spatial_dropout_prob: float = 0.25,
        real_en_samples: Optional[list[NoisySample]] = None,
        real_en_repeat: int = 12,
        seed: int = 42,
    ):
        if task not in VALID_TASKS:
            raise ValueError(f"Invalid task {task!r}; expected one of {VALID_TASKS}")
        self.task = task
        self.max_len = int(max_len)
        self.en_rows = data.en_rows if task in ("en", "unified") else []
        self.ro_rows = [_unpack_ro_row(r) for r in data.ro_rows] if task in ("ro", "unified") else []
        self.ro_repeat = max(1, int(ro_repeat))
        self.ro_long_concat_prob = max(0.0, min(0.5, float(ro_long_concat_prob)))
        self.en_contraction_repeat = max(1, int(en_contraction_repeat))
        self.clean_en_vocab = data.clean_en_vocab
        self.en_prefix_set = data.en_prefix_set
        self.ambig_ctx_free_typos = data.ambig_ctx_free_typos
        self.high_freq_kana = data.high_freq_kana
        self.ja_valid_words = data.ja_valid_words
        self.leak_guard = data.train_leak_guard
        self.context_dropout_prob = context_dropout_prob
        self.enable_en_v5_spatial = bool(enable_en_v5_spatial)
        self.enable_ro_v5_spatial = bool(enable_ro_v5_spatial)
        self.spatial_dropout_prob = float(spatial_dropout_prob)
        self.seed = seed
        self.epoch = 0

        # Modest upsampling of unambiguous EN contractions (zero external data, leak-guarded!)
        self._en_indices: list[int] = list(range(len(self.en_rows)))
        if self.en_rows and self.en_contraction_repeat > 1:
            extra_c: list[int] = []
            for i, (_ctx, w, _g) in enumerate(self.en_rows):
                if "'" in w and w.replace("'", "") in UNAMBIGUOUS_CONTRACTION_DROPS:
                    extra_c.extend([i] * (self.en_contraction_repeat - 1))
            self._en_indices.extend(extra_c)
        self._n_en = len(self._en_indices)
        self.real_en_samples: list[NoisySample] = list(real_en_samples) if (real_en_samples and task in ("en", "unified")) else []
        self.real_en_repeat = max(1, int(real_en_repeat)) if self.real_en_samples else 0
        self._n_real_en = len(self.real_en_samples) * self.real_en_repeat

        self._n_ro_raw = len(self.ro_rows)
        self._n_ro_eff = self._n_ro_raw * self.ro_repeat
        self._ro_non_guard_indices: list[int] = [i for i, (_, _, g) in enumerate(self.ro_rows) if not g]
        if not self._ro_non_guard_indices and self._n_ro_raw > 0:
            self._ro_non_guard_indices = list(range(self._n_ro_raw))
        self._ro_long_stride = (
            max(2, int(round(1.0 / self.ro_long_concat_prob)))
            if (self.ro_long_concat_prob > 0.0 and len(self._ro_non_guard_indices) >= 2 and self.max_len >= 56)
            else 0
        )

        if task == "en" and self._n_en == 0:
            raise ValueError("EN training dataset is empty")
        if task == "ro" and self._n_ro_raw == 0:
            raise ValueError("RO training dataset is empty")
        if task == "unified" and (self._n_en == 0 or self._n_ro_raw == 0):
            raise ValueError(f"Unified training dataset requires both EN and RO rows (en={self._n_en}, ro={self._n_ro_raw})")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self._n_en + self._n_real_en + self._n_ro_eff

    def estimated_lengths(self) -> list[int]:
        lens: list[int] = []
        if self.task in ("en", "unified"):
            for src_i in self._en_indices:
                ctx, w, _ = self.en_rows[src_i]
                lens.append(min(self.max_len, len(ctx) + len(w) + 2))
            if self._n_real_en > 0:
                base_rlens = [min(self.max_len, len(sp.left_ctx) + len(sp.src) + 2) for sp in self.real_en_samples]
                lens.extend(base_rlens * self.real_en_repeat)
        if self.task in ("ro", "unified"):
            for local_idx in range(self._n_ro_eff):
                if self._ro_long_stride > 0 and (local_idx % self._ro_long_stride) == 0:
                    lens.append(min(self.max_len, 74))
                else:
                    lck, k, _ = self.ro_rows[local_idx % self._n_ro_raw]
                    ctx_extra = (min(24, int(len(lck) * 1.9)) + 1) if (self.enable_ro_v5_spatial and lck) else 0
                    lens.append(min(self.max_len, ctx_extra + int(len(k) * 1.9) + 1))
        return lens

    def _build_long_ro_kana(self, seed_kana: str, seed_is_guard: bool, rng: random.Random) -> str:
        combined = seed_kana if not seed_is_guard else self.ro_rows[rng.choice(self._ro_non_guard_indices)][1]
        n_pool = len(self._ro_non_guard_indices)
        for _ in range(6):
            if len(combined) >= 28:
                break
            pick_i = self._ro_non_guard_indices[rng.randrange(n_pool)]
            extra = self.ro_rows[pick_i][1]
            cand = combined + extra
            if len(cand) > 44:
                continue
            if len(kana_to_romaji(cand, profile="hepburn")) > MAX_RO_INPUT_LEN - 2:
                continue
            combined = cand
        return combined

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        rng = random.Random(self.seed ^ ((self.epoch + 1) * 1_000_003) ^ (idx * 2_654_435_761))

        if self.task in ("en", "unified") and idx < self._n_en:
            en_src_idx = self._en_indices[idx]
            left_ctx, word, is_guard = self.en_rows[en_src_idx]
            samples = generate_en_sample(
                word=word,
                left_ctx=left_ctx,
                rng=rng,
                high_freq_en_words=self.clean_en_vocab,
                en_prefix_set=self.en_prefix_set,
                is_guard=is_guard,
                context_dropout_prob=self.context_dropout_prob,
                leak_guard=self.leak_guard,
                ambig_ctx_free_typos=self.ambig_ctx_free_typos,
                enable_v5_spatial=self.enable_en_v5_spatial,
                spatial_dropout_prob=self.spatial_dropout_prob,
            )
            if not samples:
                fb_ctx, fb_word, fb_guard = self.en_rows[(en_src_idx + 1) % len(self.en_rows)]
                samples = generate_en_sample(
                    word=fb_word,
                    left_ctx=fb_ctx,
                    rng=rng,
                    high_freq_en_words=self.clean_en_vocab,
                    en_prefix_set=self.en_prefix_set,
                    is_guard=fb_guard,
                    context_dropout_prob=self.context_dropout_prob,
                    leak_guard=self.leak_guard,
                    ambig_ctx_free_typos=self.ambig_ctx_free_typos,
                    enable_v5_spatial=self.enable_en_v5_spatial,
                    spatial_dropout_prob=self.spatial_dropout_prob,
                )
            if not samples:
                ids, _, _ = safe_encode_input("en", "", "x", max_len=self.max_len)
                if self.enable_en_v5_spatial:
                    z = [0] * len(ids)
                    zf = [(0.0, 0.0, 0.0, 0.0)] * len(ids)
                    return ids, [-100] * len(ids), z, z, zf
                return ids, [-100] * len(ids)
            sp = samples[0] if len(samples) == 1 else samples[rng.randrange(len(samples))]
            ids, edit_off, clipped = safe_encode_input("en", sp.left_ctx, sp.src, max_len=self.max_len)
            if clipped == sp.src and len(sp.tags) == len(clipped) + 1:
                tag_ids = [TAG_TO_ID[t] for t in sp.tags]
            else:
                tag_ids = [TAG_TO_ID[KEEP_TAG]] * (len(clipped) + 1)
            labels = ([-100] * edit_off) + tag_ids
            if self.enable_en_v5_spatial:
                lead = edit_off + 1
                n_act = len(clipped)
                a1_src = sp.alt1_ids if sp.alt1_ids is not None else [0] * n_act
                a2_src = sp.alt2_ids if sp.alt2_ids is not None else [0] * n_act
                sf_src = sp.spatial_feats if sp.spatial_feats is not None else [(0.0, 0.0, 0.0, 0.0)] * n_act
                alt1_full = ([0] * lead) + list(a1_src[:n_act])
                alt2_full = ([0] * lead) + list(a2_src[:n_act])
                sf_full = ([(0.0, 0.0, 0.0, 0.0)] * lead) + list(sf_src[:n_act])
                return ids, labels, alt1_full, alt2_full, sf_full
            return ids, labels

        if self._n_real_en > 0 and self._n_en <= idx < self._n_en + self._n_real_en:
            sp = self.real_en_samples[(idx - self._n_en) % len(self.real_en_samples)]
            use_ctx = sp.left_ctx
            if use_ctx and self.context_dropout_prob > 0.0 and rng.random() < self.context_dropout_prob:
                if not self.leak_guard.is_en_sample_leaked("", sp.src, sp.tgt):
                    use_ctx = ""
            ids, edit_off, clipped = safe_encode_input("en", use_ctx, sp.src, max_len=self.max_len)
            if clipped == sp.src and len(sp.tags) == len(clipped) + 1:
                sp_tags = list(sp.tags)
                tag_ids = [TAG_TO_ID[t] for t in sp.tags]
            else:
                sp_tags = [KEEP_TAG] * (len(clipped) + 1)
                tag_ids = [TAG_TO_ID[KEEP_TAG]] * (len(clipped) + 1)
            labels = ([-100] * edit_off) + tag_ids
            if self.enable_en_v5_spatial:
                lead = edit_off + 1
                n_act = len(clipped)
                a1_src, a2_src, sf_src = simulate_qwerty_spatial_features(
                    clipped, sp_tags, rng, spatial_dropout_prob=self.spatial_dropout_prob
                )
                alt1_full = ([0] * lead) + list(a1_src[:n_act])
                alt2_full = ([0] * lead) + list(a2_src[:n_act])
                sf_full = ([(0.0, 0.0, 0.0, 0.0)] * lead) + list(sf_src[:n_act])
                return ids, labels, alt1_full, alt2_full, sf_full
            return ids, labels

        local_idx = idx - self._n_en - self._n_real_en
        ro_idx = local_idx % self._n_ro_raw
        left_ctx_kana, kana, is_guard = self.ro_rows[ro_idx]
        is_long_slot = self._ro_long_stride > 0 and (local_idx % self._ro_long_stride) == 0
        samples: list[Any] = []
        if is_long_slot:
            combined_kana = self._build_long_ro_kana(kana, is_guard, rng)
            if len(combined_kana) > len(kana):
                samples = generate_ro_sample(
                    kana=combined_kana,
                    rng=rng,
                    high_freq_kana_words=self.high_freq_kana,
                    ja_valid_words=self.ja_valid_words,
                    is_guard=False,
                    leak_guard=self.leak_guard,
                    left_ctx_kana=left_ctx_kana if self.enable_ro_v5_spatial else "",
                    enable_v5_spatial=self.enable_ro_v5_spatial,
                    context_dropout_prob=self.context_dropout_prob,
                    spatial_dropout_prob=self.spatial_dropout_prob,
                )
        if not samples:
            samples = generate_ro_sample(
                kana=kana,
                rng=rng,
                high_freq_kana_words=self.high_freq_kana,
                ja_valid_words=self.ja_valid_words,
                is_guard=is_guard,
                leak_guard=self.leak_guard,
                left_ctx_kana=left_ctx_kana if self.enable_ro_v5_spatial else "",
                enable_v5_spatial=self.enable_ro_v5_spatial,
                context_dropout_prob=self.context_dropout_prob,
                spatial_dropout_prob=self.spatial_dropout_prob,
            )
        if not samples:
            # Fallback to another non-leaked row in the same dataset (never emit a leaked/empty sample)
            fb_lck, fallback_kana, fallback_guard = self.ro_rows[(ro_idx + 1) % self._n_ro_raw]
            samples = generate_ro_sample(
                kana=fallback_kana,
                rng=rng,
                high_freq_kana_words=self.high_freq_kana,
                ja_valid_words=self.ja_valid_words,
                is_guard=fallback_guard,
                leak_guard=self.leak_guard,
                left_ctx_kana=fb_lck if self.enable_ro_v5_spatial else "",
                enable_v5_spatial=self.enable_ro_v5_spatial,
                context_dropout_prob=self.context_dropout_prob,
                spatial_dropout_prob=self.spatial_dropout_prob,
            )
        if not samples:
            ids, _, _ = safe_encode_input("ro", "", "x", max_len=self.max_len, use_ro_v5=self.enable_ro_v5_spatial)
            if self.enable_ro_v5_spatial:
                z = [0] * len(ids)
                zf = [(0.0, 0.0, 0.0, 0.0)] * len(ids)
                return ids, [-100] * len(ids), z, z, zf
            return ids, [-100] * len(ids)
        sp = samples[0] if len(samples) == 1 else samples[rng.randrange(len(samples))]
        ids, edit_off, clipped = safe_encode_input(
            "ro", sp.left_ctx if self.enable_ro_v5_spatial else "", sp.src,
            max_len=self.max_len, use_ro_v5=self.enable_ro_v5_spatial,
        )
        if clipped == sp.src and len(sp.tags) == len(clipped) + 1:
            tag_ids = [TAG_TO_ID[t] for t in sp.tags]
        else:
            tag_ids = [TAG_TO_ID["$KEEP"]] * (len(clipped) + 1)
        labels = ([-100] * edit_off) + tag_ids
        if self.enable_ro_v5_spatial:
            lead = edit_off + 1
            a1_src = sp.alt1_ids if sp.alt1_ids is not None else [0] * len(clipped)
            a2_src = sp.alt2_ids if sp.alt2_ids is not None else [0] * len(clipped)
            sf_src = sp.spatial_feats if sp.spatial_feats is not None else [(0.0, 0.0, 0.0, 0.0)] * len(clipped)
            n_act = len(clipped)
            alt1_full = ([0] * lead) + list(a1_src[:n_act])
            alt2_full = ([0] * lead) + list(a2_src[:n_act])
            sf_full = ([(0.0, 0.0, 0.0, 0.0)] * lead) + list(sf_src[:n_act])
            return ids, labels, alt1_full, alt2_full, sf_full
        return ids, labels


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups sequences of similar length into batches to minimize padding waste."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        *,
        bucket_mult: int = 32,
        seed: int = 42,
    ):
        self.lengths = lengths
        self.batch_size = max(1, int(batch_size))
        self.bucket_mult = max(2, int(bucket_mult))
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch * 7919)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        mega = self.batch_size * self.bucket_mult
        batches: list[list[int]] = []
        for start in range(0, len(indices), mega):
            chunk = indices[start : start + mega]
            chunk.sort(key=lambda i: self.lengths[i])
            for b_start in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b_start : b_start + self.batch_size])
        rng.shuffle(batches)
        yield from batches


def collate_qwerty_batch(batch: list[tuple[Any, ...]]) -> tuple[torch.Tensor, ...]:
    pad_id = CHAR_TO_ID[PAD_TOKEN]
    has_spatial = len(batch[0]) == 5
    max_t = max(len(item[0]) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_t), dtype=torch.long)
    labels = torch.full((bsz, max_t), -100, dtype=torch.long)
    if has_spatial:
        feat_dim = len(batch[0][4][0]) if batch[0][4] else 4
        alt1_ids = torch.zeros((bsz, max_t), dtype=torch.long)
        alt2_ids = torch.zeros((bsz, max_t), dtype=torch.long)
        spatial_feats = torch.zeros((bsz, max_t, feat_dim), dtype=torch.float32)
        for i, (ids, lbls, a1, a2, sf) in enumerate(batch):
            t = len(ids)
            input_ids[i, :t] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :t] = 1
            labels[i, :t] = torch.tensor(lbls, dtype=torch.long)
            alt1_ids[i, :t] = torch.tensor(a1[:t], dtype=torch.long)
            alt2_ids[i, :t] = torch.tensor(a2[:t], dtype=torch.long)
            spatial_feats[i, :t] = torch.tensor(sf[:t], dtype=torch.float32)
        return input_ids, attention_mask, labels, alt1_ids, alt2_ids, spatial_feats

    for i, (ids, lbls) in enumerate(batch):
        t = len(ids)
        input_ids[i, :t] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :t] = 1
        labels[i, :t] = torch.tensor(lbls, dtype=torch.long)
    return input_ids, attention_mask, labels


def build_deterministic_val_cases(
    data: CorpusSplitData,
    *,
    task: str = "unified",
    val_seed: int = 202604,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically materialize fixed internal validation cases from clean `val_en` & `val_ro`.

    Uses a Gold-only leak guard so internal Val cases never collide with held-out Gold 600.
    This split is the ONLY split used for epoch checkpoint selection and `tau` threshold sweeps.
    """
    if task not in VALID_TASKS:
        raise ValueError(f"Invalid task {task!r}; expected one of {VALID_TASKS}")
    need_en = task in ("en", "unified")
    need_ro = task in ("ro", "unified")
    gold_only_guard = build_eval_leak_guard(
        gold_en=data.gold_en if need_en else [],
        gold_ro=data.gold_ro if need_ro else [],
    )
    rng = random.Random(val_seed)

    val_en_cases: list[dict[str, Any]] = []
    if need_en:
        for row in data.val_en_rows:
            word = str(row["word"])
            left_ctx = str(row.get("left_ctx") or "")
            is_guard = bool(row.get("is_guard", False))
            samples = generate_en_sample(
                word=word,
                left_ctx=left_ctx,
                rng=rng,
                high_freq_en_words=data.clean_en_vocab,
                en_prefix_set=data.en_prefix_set,
                is_guard=is_guard,
                context_dropout_prob=0.35,
                leak_guard=gold_only_guard,
                ambig_ctx_free_typos=data.ambig_ctx_free_typos,
            )
            if not samples:
                continue
            # Reconstruct full end-to-end target (for 2-pass multi-edit, src=pass[0].src, tgt=pass[-1].tgt)
            first = samples[0]
            final_tgt = samples[-1].tgt
            val_en_cases.append(
                {
                    "mode": "en",
                    "category": first.category.replace("_pass", ""),
                    "left_ctx": first.left_ctx,
                    "src": first.src,
                    "tgt": final_tgt,
                }
            )

    val_ro_cases: list[dict[str, Any]] = []
    if need_ro:
        for row in data.val_ro_rows:
            kana = str(row["kana"])
            is_guard = bool(row.get("is_guard", False))
            samples = generate_ro_sample(
                kana=kana,
                rng=rng,
                high_freq_kana_words=data.high_freq_kana,
                ja_valid_words=data.ja_valid_words,
                is_guard=is_guard,
                leak_guard=gold_only_guard,
            )
            if not samples:
                continue
            first = samples[0]
            final_tgt = samples[-1].tgt
            # Assert roundtrip sanity on clean/noisy targets
            assert apply_qwerty_tags(first.src, first.tags) == first.tgt
            val_ro_cases.append(
                {
                    "mode": "ro",
                    "category": first.category.replace("_pass", ""),
                    "left_ctx": "",
                    "src": first.src,
                    "tgt": final_tgt,
                    "kana": romaji_to_kana(final_tgt),
                }
            )
        # Add deterministic long-concatenated RO validation cases (pos 55..78) with ZERO peek at AJIMEE/Anthy
        ng_kanas = [str(r["kana"]) for r in data.val_ro_rows if not bool(r.get("is_guard", False))]
        if len(ng_kanas) >= 20:
            n_long = min(200, len(data.val_ro_rows) // 6)
            for _ in range(n_long):
                combined = ng_kanas[rng.randrange(len(ng_kanas))]
                for _j in range(6):
                    if len(combined) >= 28:
                        break
                    cand = combined + ng_kanas[rng.randrange(len(ng_kanas))]
                    if len(cand) > 42:
                        continue
                    if len(kana_to_romaji(cand, profile="hepburn")) > MAX_RO_INPUT_LEN - 2:
                        continue
                    combined = cand
                if len(combined) < 26:
                    continue
                samples = generate_ro_sample(
                    kana=combined,
                    rng=rng,
                    high_freq_kana_words=data.high_freq_kana,
                    ja_valid_words=data.ja_valid_words,
                    is_guard=False,
                    leak_guard=gold_only_guard,
                )
                if not samples:
                    continue
                first = samples[0]
                final_tgt = samples[-1].tgt
                assert apply_qwerty_tags(first.src, first.tags) == first.tgt
                val_ro_cases.append(
                    {
                        "mode": "ro",
                        "category": f"long_{first.category.replace('_pass', '')}",
                        "left_ctx": "",
                        "src": first.src,
                        "tgt": final_tgt,
                        "kana": romaji_to_kana(final_tgt),
                    }
                )

    return val_en_cases, val_ro_cases


def build_deterministic_ro_v5_val_cases(
    data: CorpusSplitData,
    *,
    val_seed: int = 202604,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic RO v5 validation cases: `(no_spatial_cases, touchscreen_spatial_cases)`."""
    gold_only_guard = build_eval_leak_guard(gold_en=[], gold_ro=data.gold_ro)
    rng_no_sp = random.Random(val_seed)
    rng_sp = random.Random(val_seed + 17)
    no_spatial: list[dict[str, Any]] = []
    spatial: list[dict[str, Any]] = []

    for row in data.val_ro_rows:
        kana = str(row["kana"])
        lck = str(row.get("left_ctx_kana") or "")
        is_guard = bool(row.get("is_guard", False))

        s_ns = generate_ro_sample(
            kana=kana,
            rng=rng_no_sp,
            high_freq_kana_words=data.high_freq_kana,
            ja_valid_words=data.ja_valid_words,
            is_guard=is_guard,
            leak_guard=gold_only_guard,
            left_ctx_kana=lck,
            enable_v5_spatial=True,
            context_dropout_prob=0.35,
            spatial_dropout_prob=1.0,
        )
        if s_ns:
            first, final_tgt = s_ns[0], s_ns[-1].tgt
            no_spatial.append(
                {
                    "mode": "ro",
                    "category": first.category.replace("_pass", ""),
                    "left_ctx": first.left_ctx,
                    "src": first.src,
                    "tgt": final_tgt,
                    "kana": romaji_to_kana(final_tgt),
                    "spatial_input": None,
                }
            )

        s_sp = generate_ro_sample(
            kana=kana,
            rng=rng_sp,
            high_freq_kana_words=data.high_freq_kana,
            ja_valid_words=data.ja_valid_words,
            is_guard=is_guard,
            leak_guard=gold_only_guard,
            left_ctx_kana=lck,
            enable_v5_spatial=True,
            context_dropout_prob=0.35,
            spatial_dropout_prob=0.0,
        )
        if s_sp:
            first, final_tgt = s_sp[0], s_sp[-1].tgt
            sp_in = (first.alt1_ids, first.alt2_ids, first.spatial_feats) if first.spatial_feats is not None else None
            spatial.append(
                {
                    "mode": "ro",
                    "category": first.category.replace("_pass", ""),
                    "left_ctx": first.left_ctx,
                    "src": first.src,
                    "tgt": final_tgt,
                    "kana": romaji_to_kana(final_tgt),
                    "spatial_input": sp_in,
                }
            )
    return no_spatial, spatial


def build_deterministic_en_v5_val_cases(
    data: CorpusSplitData,
    *,
    val_seed: int = 202604,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic EN v5 validation cases: `(no_spatial_cases, touchscreen_spatial_cases)`."""
    gold_only_guard = build_eval_leak_guard(gold_en=data.gold_en, gold_ro=[])
    rng_no_sp = random.Random(val_seed)
    rng_sp = random.Random(val_seed + 17)
    no_spatial: list[dict[str, Any]] = []
    spatial: list[dict[str, Any]] = []

    for row in data.val_en_rows:
        word = str(row["word"])
        left_ctx = str(row.get("left_ctx") or "")
        is_guard = bool(row.get("is_guard", False))

        s_ns = generate_en_sample(
            word=word,
            left_ctx=left_ctx,
            rng=rng_no_sp,
            high_freq_en_words=data.clean_en_vocab,
            en_prefix_set=data.en_prefix_set,
            is_guard=is_guard,
            context_dropout_prob=0.35,
            leak_guard=gold_only_guard,
            ambig_ctx_free_typos=data.ambig_ctx_free_typos,
            enable_v5_spatial=True,
            spatial_dropout_prob=1.0,
        )
        if s_ns:
            first, final_tgt = s_ns[0], s_ns[-1].tgt
            no_spatial.append(
                {
                    "mode": "en",
                    "category": first.category.replace("_pass", ""),
                    "left_ctx": first.left_ctx,
                    "src": first.src,
                    "tgt": final_tgt,
                    "spatial_input": None,
                }
            )

        s_sp = generate_en_sample(
            word=word,
            left_ctx=left_ctx,
            rng=rng_sp,
            high_freq_en_words=data.clean_en_vocab,
            en_prefix_set=data.en_prefix_set,
            is_guard=is_guard,
            context_dropout_prob=0.35,
            leak_guard=gold_only_guard,
            ambig_ctx_free_typos=data.ambig_ctx_free_typos,
            enable_v5_spatial=True,
            spatial_dropout_prob=0.0,
        )
        if s_sp:
            first, final_tgt = s_sp[0], s_sp[-1].tgt
            sp_in = (first.alt1_ids, first.alt2_ids, first.spatial_feats) if first.spatial_feats is not None else None
            spatial.append(
                {
                    "mode": "en",
                    "category": first.category.replace("_pass", ""),
                    "left_ctx": first.left_ctx,
                    "src": first.src,
                    "tgt": final_tgt,
                    "spatial_input": sp_in,
                }
            )
    return no_spatial, spatial
