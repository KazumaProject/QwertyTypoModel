"""HF-native corpus loader, Round-12 noise dynamic training dataset, length-bucket sampler,
and deterministic internal Val builder for Sumire QWERTY English & Romaji Typo Correction.

Zero local SSD bloat: downloads shards into a temporary staging dir, strictly verifies
`MANIFEST.json` SHA-256 + `qa_all_passed == True`, enforces input-level `EvalLeakGuard`
on all 300 Gold EN + 300 Gold RO + Val rows, and supports clean deletion on exit.
"""

from __future__ import annotations

import json
import random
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
    build_en_prefix_and_ambiguity_sets,
    generate_en_sample,
    generate_ro_sample,
)
from .qa import is_valid_sha256_hex, verify_manifest_entry
from .resources import load_en_clean_lexicon, load_ja_common_words
from .romaji import romaji_to_kana
from .vocab import (
    CHAR_TO_ID,
    MAX_SEQ_LEN,
    PAD_TOKEN,
    TAG_TO_ID,
    VALID_TASKS,
    apply_qwerty_tags,
)


@dataclass
class CorpusSplitData:
    en_rows: list[tuple[str, str, bool]]  # (left_ctx, word, is_guard)
    ro_rows: list[tuple[str, bool]]       # (kana, is_guard)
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

    ro_rows: list[tuple[str, bool]] = []
    ro_kana_counts: Counter[str] = Counter()
    if need_ro:
        for sp in ro_shard_paths:
            tbl = pq.read_table(sp, columns=["kana", "is_guard"])
            kanas = tbl["kana"].to_pylist()
            guards = tbl["is_guard"].to_pylist()
            for k, g in zip(kanas, guards):
                ro_rows.append((k, bool(g)))
                if len(k) <= 6:
                    ro_kana_counts[k] += 1
                if max_ro_rows > 0 and len(ro_rows) >= max_ro_rows:
                    break
            del tbl, kanas, guards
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

    # Strict input-level EvalLeakGuard covering ALL active-task Gold + Val rows
    train_leak_guard = build_eval_leak_guard(
        gold_en=gold_en,
        gold_ro=gold_ro,
        val_en_rows=val_en_rows,
        val_ro_rows=val_ro_rows,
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


class DynamicQwertyTrainDataset(Dataset):
    """Online Round-12 dynamic-noise training dataset for EN-only, RO-only, or unified QWERTY models."""

    def __init__(
        self,
        data: CorpusSplitData,
        *,
        task: str = "unified",
        max_len: int = MAX_SEQ_LEN,
        ro_repeat: int = 2,
        context_dropout_prob: float = 0.35,
        seed: int = 42,
    ):
        if task not in VALID_TASKS:
            raise ValueError(f"Invalid task {task!r}; expected one of {VALID_TASKS}")
        self.task = task
        self.max_len = int(max_len)
        self.en_rows = data.en_rows if task in ("en", "unified") else []
        self.ro_rows = data.ro_rows if task in ("ro", "unified") else []
        self.ro_repeat = max(1, int(ro_repeat))
        self.clean_en_vocab = data.clean_en_vocab
        self.en_prefix_set = data.en_prefix_set
        self.ambig_ctx_free_typos = data.ambig_ctx_free_typos
        self.high_freq_kana = data.high_freq_kana
        self.ja_valid_words = data.ja_valid_words
        self.leak_guard = data.train_leak_guard
        self.context_dropout_prob = context_dropout_prob
        self.seed = seed
        self.epoch = 0

        self._n_en = len(self.en_rows)
        self._n_ro_raw = len(self.ro_rows)
        self._n_ro_eff = self._n_ro_raw * self.ro_repeat
        if task == "en" and self._n_en == 0:
            raise ValueError("EN training dataset is empty")
        if task == "ro" and self._n_ro_raw == 0:
            raise ValueError("RO training dataset is empty")
        if task == "unified" and (self._n_en == 0 or self._n_ro_raw == 0):
            raise ValueError(f"Unified training dataset requires both EN and RO rows (en={self._n_en}, ro={self._n_ro_raw})")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self._n_en + self._n_ro_eff

    def estimated_lengths(self) -> list[int]:
        lens: list[int] = []
        if self.task in ("en", "unified"):
            for ctx, w, _ in self.en_rows:
                lens.append(min(self.max_len, len(ctx) + len(w) + 2))
        if self.task in ("ro", "unified"):
            ro_lens = [min(self.max_len, int(len(k) * 1.9) + 1) for k, _ in self.ro_rows]
            for _ in range(self.ro_repeat):
                lens.extend(ro_lens)
        return lens

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        rng = random.Random(self.seed ^ ((self.epoch + 1) * 1_000_003) ^ (idx * 2_654_435_761))

        if self.task == "en" or (self.task == "unified" and idx < self._n_en):
            left_ctx, word, is_guard = self.en_rows[idx]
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
            )
            if not samples:
                fb_ctx, fb_word, fb_guard = self.en_rows[(idx + 1) % self._n_en]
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
                )
            if not samples:
                ids, _, _ = safe_encode_input("en", "", "x", max_len=self.max_len)
                return ids, [-100] * len(ids)
            sp = samples[0] if len(samples) == 1 else samples[rng.randrange(len(samples))]
            ids, edit_off, clipped = safe_encode_input("en", sp.left_ctx, sp.src, max_len=self.max_len)
            if clipped == sp.src and len(sp.tags) == len(clipped) + 1:
                tag_ids = [TAG_TO_ID[t] for t in sp.tags]
            else:
                tag_ids = [TAG_TO_ID["$KEEP"]] * (len(clipped) + 1)
            labels = ([-100] * edit_off) + tag_ids
            return ids, labels

        ro_idx = (idx - self._n_en) % self._n_ro_raw
        kana, is_guard = self.ro_rows[ro_idx]
        samples = generate_ro_sample(
            kana=kana,
            rng=rng,
            high_freq_kana_words=self.high_freq_kana,
            ja_valid_words=self.ja_valid_words,
            is_guard=is_guard,
            leak_guard=self.leak_guard,
        )
        if not samples:
            # Fallback to another non-leaked row in the same dataset (never emit a leaked/empty sample)
            fallback_kana, fallback_guard = self.ro_rows[(ro_idx + 1) % self._n_ro_raw]
            samples = generate_ro_sample(
                kana=fallback_kana,
                rng=rng,
                high_freq_kana_words=self.high_freq_kana,
                ja_valid_words=self.ja_valid_words,
                is_guard=fallback_guard,
                leak_guard=self.leak_guard,
            )
        if not samples:
            ids, _, _ = safe_encode_input("ro", "", "x", max_len=self.max_len)
            return ids, [-100] * len(ids)
        sp = samples[0] if len(samples) == 1 else samples[rng.randrange(len(samples))]
        ids, edit_off, clipped = safe_encode_input("ro", "", sp.src, max_len=self.max_len)
        if clipped == sp.src and len(sp.tags) == len(clipped) + 1:
            tag_ids = [TAG_TO_ID[t] for t in sp.tags]
        else:
            tag_ids = [TAG_TO_ID["$KEEP"]] * (len(clipped) + 1)
        labels = ([-100] * edit_off) + tag_ids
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


def collate_qwerty_batch(
    batch: list[tuple[list[int], list[int]]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pad_id = CHAR_TO_ID[PAD_TOKEN]
    max_t = max(len(ids) for ids, _ in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_t), dtype=torch.long)
    labels = torch.full((bsz, max_t), -100, dtype=torch.long)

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

    return val_en_cases, val_ro_cases
