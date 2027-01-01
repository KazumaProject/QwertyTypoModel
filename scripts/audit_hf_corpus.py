#!/usr/bin/env python3
"""Full-Corpus Streaming Audit for an HF Dataset Repo without filling local SSD.

Strict Completeness & Integrity Guarantees:
  - REQUIRES `MANIFEST.json` by default (fails immediately if missing/corrupted — NEVER relaxes counts to 1/0!).
  - Enforces mode-specific hard count floors (`smoke`: 6k/3k/500/500, `pilot`: 300k/150k/5k/5k, `full`: 30M/15M/20k/20k).
  - Verifies 100% file presence against `MANIFEST.json["files"]`, zero untracked extra parquet shards,
    and SHA-256 checksum parity for EVERY file in the manifest.
  - Streams 100% of ALL rows across ALL shards (`--max-shards 0` = all) through all 8 QA gates
    (including 100% full-corpus dynamic conflict/ambiguity & input-level eval overlap audit for smoke/pilot!).
  - Deletes every temporary file immediately on exit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterator

import os
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwerty_typo.qa import (
    is_valid_sha256_hex as _is_valid_sha256_hex,
    run_qa_audit_on_iterables,
    verify_manifest_entry as _verify_manifest_entry,
)
from build_hf_corpus import collect_external_eval_texts_for_leak_guard

# Hard non-negotiable minimum floors per build mode (cannot be bypassed by a forged/missing manifest!)
MODE_MIN_FLOORS: dict[str, dict[str, int]] = {
    "smoke": {"en_rows": 6_000, "ro_rows": 3_000, "val_en_rows": 500, "val_ro_rows": 500},
    "pilot": {"en_rows": 300_000, "ro_rows": 150_000, "val_en_rows": 5_000, "val_ro_rows": 5_000},
    "medium": {"en_rows": 10_000_000, "ro_rows": 5_000_000, "val_en_rows": 10_000, "val_ro_rows": 10_000},
    "full": {"en_rows": 30_000_000, "ro_rows": 15_000_000, "val_en_rows": 20_000, "val_ro_rows": 20_000},
    "ro_v3_smoke": {"en_rows": 0, "ro_rows": 3_000, "val_en_rows": 0, "val_ro_rows": 500},
    "ro_v3": {"en_rows": 0, "ro_rows": 12_000_000, "val_en_rows": 0, "val_ro_rows": 15_000},
    "v3_smoke": {"en_rows": 6_000, "ro_rows": 3_000, "val_en_rows": 500, "val_ro_rows": 500},
    "v3": {"en_rows": 12_000_000, "ro_rows": 12_000_000, "val_en_rows": 15_000, "val_ro_rows": 15_000},
}


def _stream_hf_parquet_shards(
    repo_id: str,
    shard_paths: list[str],
    prefix: str,
    tmp_dir: Path,
    manifest_files: dict[str, dict[str, Any]],
    checksum_failures: list[str],
    verified_files: set[str],
    enforce_manifest: bool = True,
) -> Iterator[dict[str, Any]]:
    pfx = f"{prefix}/" if prefix else ""
    for sf in shard_paths:
        lp = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=sf, local_dir=str(tmp_dir)))
        try:
            rel = sf[len(pfx) :] if pfx and sf.startswith(pfx) else sf
            if enforce_manifest:
                _verify_manifest_entry(rel, lp, manifest_files, checksum_failures, verified_files)
            tbl = pq.read_table(lp)
            for row in tbl.to_pylist():
                yield row
        finally:
            lp.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Full-corpus 8-Gate audit of Sumire QWERTY corpus directly from HF.")
    p.add_argument("--hf-repo", type=str, default="KazumaNaka/sumire-qwerty-typo-corpus-v1")
    p.add_argument("--path-prefix", type=str, default="pilot")
    p.add_argument("--max-shards", type=int, default=0, help="0 = audit 100% of ALL shards (required for full sign-off)")
    p.add_argument("--min-en-rows", type=int, default=0, help="Explicit minimum EN rows (required if --allow-missing-manifest)")
    p.add_argument("--min-ro-rows", type=int, default=0, help="Explicit minimum RO rows (required if --allow-missing-manifest)")
    p.add_argument("--min-val-en-rows", type=int, default=0, help="Explicit minimum Val EN rows")
    p.add_argument("--min-val-ro-rows", type=int, default=0, help="Explicit minimum Val RO rows")
    p.add_argument("--allow-missing-manifest", action="store_true", help="Legacy debug only; requires explicit --min-*-rows > 0")
    p.add_argument("--print-samples", type=int, default=20)
    args = p.parse_args()

    api = HfApi()
    files = sorted(api.list_repo_files(repo_id=args.hf_repo, repo_type="dataset"))
    files_set = set(files)
    prefix = args.path_prefix.strip("/")
    pfx = f"{prefix}/" if prefix else ""

    en_shards = [f for f in files if f.startswith(f"{pfx}en_train/") and f.endswith(".parquet")]
    ro_shards = [f for f in files if f.startswith(f"{pfx}ro_train/") and f.endswith(".parquet")]
    if args.max_shards > 0:
        en_shards = en_shards[: args.max_shards]
        ro_shards = ro_shards[: args.max_shards]

    print(
        f"[AUDIT] Repo={args.hf_repo} prefix={prefix} "
        f"en_shards={len(en_shards)} ro_shards={len(ro_shards)} full_scan={args.max_shards == 0}",
        flush=True,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="sumire_qwerty_audit_"))
    try:
        manifest: dict[str, Any] = {}
        manifest_file = f"{pfx}MANIFEST.json"
        if manifest_file in files_set:
            lp = Path(hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename=manifest_file, local_dir=str(tmp_dir)))
            manifest = json.loads(lp.read_text(encoding="utf-8"))
            lp.unlink(missing_ok=True)
            print(
                f"[AUDIT] Loaded MANIFEST.json (git_sha={manifest.get('git_sha', '')[:8]}, "
                f"mode={manifest.get('mode')}, qa_all_passed={manifest.get('qa_all_passed')})",
                flush=True,
            )
        else:
            if not args.allow_missing_manifest:
                fail_report = {
                    "all_passed": False,
                    "manifest_check": {
                        "manifest_present": False,
                        "passed": False,
                        "error": f"Required {manifest_file} is missing on {args.hf_repo}! Refusing to relax completeness gates.",
                    },
                }
                print(json.dumps(fail_report, ensure_ascii=False, indent=2))
                sys.exit(2)
            if min(args.min_en_rows, args.min_ro_rows, args.min_val_en_rows, args.min_val_ro_rows) <= 0:
                raise RuntimeError(
                    "--allow-missing-manifest requires explicit positive --min-en-rows, --min-ro-rows, "
                    "--min-val-en-rows, and --min-val-ro-rows!"
                )

        manifest_files: dict[str, dict[str, Any]] = manifest.get("files", {})
        manifest_counts: dict[str, Any] = manifest.get("counts", {})
        manifest_mode = str(manifest.get("mode", ""))
        manifest_leak_policy = str(manifest.get("leak_policy", "strict_gold"))
        mode_floors = MODE_MIN_FLOORS.get(manifest_mode, {})

        # Strictly require mode floor AND manifest counts (never silently relax to 1/0!)
        if manifest:
            if manifest_mode not in MODE_MIN_FLOORS:
                raise RuntimeError(f"Unknown or missing mode in MANIFEST.json: {manifest_mode!r}")
            if args.max_shards == 0:
                expected_en_min = max(args.min_en_rows, int(manifest_counts.get("en_rows", 0)), mode_floors["en_rows"])
                expected_ro_min = max(args.min_ro_rows, int(manifest_counts.get("ro_rows", 0)), mode_floors["ro_rows"])
            else:
                expected_en_min = max(args.min_en_rows, 1 if mode_floors["en_rows"] > 0 else 0)
                expected_ro_min = max(args.min_ro_rows, 1 if mode_floors["ro_rows"] > 0 else 0)
            expected_val_en_min = max(args.min_val_en_rows, int(manifest_counts.get("val_en_rows", 0)), mode_floors["val_en_rows"])
            expected_val_ro_min = max(args.min_val_ro_rows, int(manifest_counts.get("val_ro_rows", 0)), mode_floors["val_ro_rows"])
        else:
            expected_en_min = args.min_en_rows
            expected_ro_min = args.min_ro_rows
            expected_val_en_min = args.min_val_en_rows
            expected_val_ro_min = args.min_val_ro_rows

        checksum_failures: list[str] = []
        verified_files: set[str] = set()
        missing_manifest_files: list[str] = []
        unexpected_extra_parquet: list[str] = []

        if manifest:
            for rel, meta in sorted(manifest_files.items()):
                if f"{pfx}{rel}" not in files_set:
                    missing_manifest_files.append(rel)
                elif not isinstance(meta, dict) or not _is_valid_sha256_hex(meta.get("sha256")):
                    checksum_failures.append(f"{rel}:missing_or_invalid_sha256")
            expected_rel_set = set(manifest_files.keys()) | {"MANIFEST.json"}
            for f in files:
                if f.startswith(pfx) and f.endswith(".parquet"):
                    rel = f[len(pfx) :]
                    if rel not in expected_rel_set:
                        unexpected_extra_parquet.append(rel)
            # Verify SHA-256 + byte size of ALL non-parquet files in MANIFEST.json too
            for rel in sorted(manifest_files):
                if rel.endswith(".parquet") or rel in missing_manifest_files:
                    continue
                if any(cf.startswith(f"{rel}:") for cf in checksum_failures):
                    continue
                lp = Path(hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename=f"{pfx}{rel}", local_dir=str(tmp_dir)))
                try:
                    _verify_manifest_entry(rel, lp, manifest_files, checksum_failures, verified_files)
                finally:
                    lp.unlink(missing_ok=True)

        val_en_rows: list[dict[str, Any]] = []
        val_en_file = f"{pfx}eval/val_en.parquet"
        if val_en_file in files_set:
            lp = Path(hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename=val_en_file, local_dir=str(tmp_dir)))
            try:
                if manifest:
                    _verify_manifest_entry("eval/val_en.parquet", lp, manifest_files, checksum_failures, verified_files)
                val_en_rows = pq.read_table(lp).to_pylist()
            finally:
                lp.unlink(missing_ok=True)

        val_ro_rows: list[dict[str, Any]] = []
        val_ro_file = f"{pfx}eval/val_ro.parquet"
        if val_ro_file in files_set:
            lp = Path(hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename=val_ro_file, local_dir=str(tmp_dir)))
            try:
                if manifest:
                    _verify_manifest_entry("eval/val_ro.parquet", lp, manifest_files, checksum_failures, verified_files)
                val_ro_rows = pq.read_table(lp).to_pylist()
            finally:
                lp.unlink(missing_ok=True)

        ext_en_texts: list[str] = []
        ext_ro_kana: list[str] = []
        if manifest_leak_policy == "external":
            print("[AUDIT] leak_policy=external -> loading external/sealed eval sets for independent Gate 6 re-audit...", flush=True)
            ext_en_texts, ext_ro_kana = collect_external_eval_texts_for_leak_guard(
                token=os.environ.get("HF_TOKEN", "").strip() or None
            )
            print(f"[AUDIT] External eval isolation loaded: EN_texts={len(ext_en_texts):,}, RO_kana={len(ext_ro_kana):,}", flush=True)

        ro_context_dedup = bool(manifest.get("ro_context_dedup", manifest_mode in ("ro_v3", "ro_v3_smoke", "v3", "v3_smoke")))
        en_val_nonempty_ctx = bool(manifest.get("en_val_nonempty_ctx", manifest_mode in ("v3", "v3_smoke")))
        report = run_qa_audit_on_iterables(
            en_rows_iter=_stream_hf_parquet_shards(
                args.hf_repo, en_shards, prefix, tmp_dir, manifest_files, checksum_failures, verified_files,
                enforce_manifest=bool(manifest),
            ),
            ro_rows_iter=_stream_hf_parquet_shards(
                args.hf_repo, ro_shards, prefix, tmp_dir, manifest_files, checksum_failures, verified_files,
                enforce_manifest=bool(manifest),
            ),
            val_en_rows=val_en_rows or None,
            val_ro_rows=val_ro_rows or None,
            expected_en_min=expected_en_min,
            expected_ro_min=expected_ro_min,
            expected_val_en_min=expected_val_en_min,
            expected_val_ro_min=expected_val_ro_min,
            noise_sample_n=20_000,
            seed=123,
            external_en_texts=ext_en_texts,
            external_ro_kana=ext_ro_kana,
            leak_policy=manifest_leak_policy,
            ro_context_dedup=ro_context_dedup,
            en_val_nonempty_ctx=en_val_nonempty_ctx,
        )

        manifest_ok = (
            bool(manifest)
            and manifest.get("qa_all_passed") is True
            and len(missing_manifest_files) == 0
            and len(unexpected_extra_parquet) == 0
            and len(checksum_failures) == 0
            and (args.max_shards > 0 or len(verified_files) == len(manifest_files))
        )
        if not manifest and args.allow_missing_manifest:
            manifest_ok = True

        report["manifest_check"] = {
            "manifest_present": bool(manifest),
            "manifest_mode": manifest_mode,
            "manifest_qa_all_passed": manifest.get("qa_all_passed") if manifest else False,
            "verified_files_count": len(verified_files),
            "expected_files_count": len(manifest_files),
            "missing_manifest_files": missing_manifest_files,
            "unexpected_extra_parquet": unexpected_extra_parquet,
            "checksum_failures": checksum_failures,
            "passed": manifest_ok,
        }
        if not manifest_ok:
            report["all_passed"] = False

        print(json.dumps({k: v for k, v in report.items() if k != "inspection_samples"}, ensure_ascii=False, indent=2))

        n = args.print_samples
        print("\n=== Human Inspection: EN Clean Samples ===")
        for r in report["inspection_samples"]["en_clean"][:n]:
            print(f"  ctx={r['left_ctx']!r:18s} word={r['word']!r:16s} tier={r['freq_tier']} guard={r['is_guard']}")

        print("\n=== Human Inspection: RO Clean Samples ===")
        for r in report["inspection_samples"]["ro_clean"][:n]:
            print(f"  kana={r['kana']!r:24s} bkt={r['len_bucket']} guard={r['is_guard']}")

        print("\n=== Human Inspection: EN Noisy Samples ===")
        for r in report["inspection_samples"]["en_noisy"][:n]:
            print(f"  [{r['cat']:10s}] ctx={r['ctx']!r:16s} {r['src']} -> {r['tgt']}")

        print("\n=== Human Inspection: RO Noisy Samples ===")
        for r in report["inspection_samples"]["ro_noisy"][:n]:
            print(f"  [{r['cat']:10s}] {r['src']} -> {r['tgt']}  (kana={r['kana']})")

        if not report["all_passed"]:
            sys.exit(2)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
