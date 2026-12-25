#!/usr/bin/env python3
"""Full-Corpus Streaming Audit for an HF Dataset Repo without filling local SSD.

Downloads shards one-by-one into /tmp, verifies MANIFEST.json SHA-256 checksums,
streams 100% of ALL rows across ALL shards (`--max-shards 0` = all) through all 8 QA gates
(Gate 0 Completeness through Gate 7 Conflict/Ambiguity + Generated-Eval Zero-Overlap),
prints human-inspection tables, and deletes every temporary file immediately.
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

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwerty_typo.qa import run_qa_audit_on_iterables


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stream_hf_parquet_shards(
    repo_id: str,
    shard_paths: list[str],
    prefix: str,
    tmp_dir: Path,
    manifest_files: dict[str, dict[str, Any]],
    checksum_failures: list[str],
) -> Iterator[dict[str, Any]]:
    pfx = f"{prefix}/" if prefix else ""
    for sf in shard_paths:
        lp = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=sf, local_dir=str(tmp_dir)))
        try:
            rel = sf[len(pfx) :] if pfx and sf.startswith(pfx) else sf
            if rel in manifest_files:
                expected_sha = manifest_files[rel].get("sha256")
                if expected_sha and _sha256_file(lp) != expected_sha:
                    checksum_failures.append(rel)
            tbl = pq.read_table(lp)
            for row in tbl.to_pylist():
                yield row
        finally:
            lp.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Full-corpus 8-Gate audit of Sumire QWERTY corpus directly from HF.")
    p.add_argument("--hf-repo", type=str, default="KazumaNaka/sumire-qwerty-typo-corpus-v1")
    p.add_argument("--path-prefix", type=str, default="pilot")
    p.add_argument("--max-shards", type=int, default=0, help="0 = audit 100% of ALL shards (recommended)")
    p.add_argument("--min-en-rows", type=int, default=0, help="Override minimum EN rows (defaults to MANIFEST.json)")
    p.add_argument("--min-ro-rows", type=int, default=0, help="Override minimum RO rows (defaults to MANIFEST.json)")
    p.add_argument("--print-samples", type=int, default=20)
    args = p.parse_args()

    api = HfApi()
    files = sorted(api.list_repo_files(repo_id=args.hf_repo, repo_type="dataset"))
    prefix = args.path_prefix.strip("/")
    en_shards = [f for f in files if f.startswith(f"{prefix}/en_train/") and f.endswith(".parquet")]
    ro_shards = [f for f in files if f.startswith(f"{prefix}/ro_train/") and f.endswith(".parquet")]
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
        manifest_file = f"{prefix}/MANIFEST.json"
        if manifest_file in files:
            lp = Path(hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename=manifest_file, local_dir=str(tmp_dir)))
            manifest = json.loads(lp.read_text(encoding="utf-8"))
            lp.unlink(missing_ok=True)
            print(f"[AUDIT] Loaded MANIFEST.json (git_sha={manifest.get('git_sha', '')[:8]}, mode={manifest.get('mode')})", flush=True)

        manifest_files = manifest.get("files", {})
        manifest_counts = manifest.get("counts", {})
        expected_en_min = args.min_en_rows or (int(manifest_counts.get("en_rows", 1)) if args.max_shards == 0 else 1)
        expected_ro_min = args.min_ro_rows or (int(manifest_counts.get("ro_rows", 1)) if args.max_shards == 0 else 1)
        expected_val_en_min = int(manifest_counts.get("val_en_rows", 0))
        expected_val_ro_min = int(manifest_counts.get("val_ro_rows", 0))

        checksum_failures: list[str] = []

        val_en_rows: list[dict[str, Any]] = []
        val_en_file = f"{prefix}/eval/val_en.parquet"
        if val_en_file in files:
            lp = Path(hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename=val_en_file, local_dir=str(tmp_dir)))
            if "eval/val_en.parquet" in manifest_files:
                if _sha256_file(lp) != manifest_files["eval/val_en.parquet"].get("sha256"):
                    checksum_failures.append("eval/val_en.parquet")
            val_en_rows = pq.read_table(lp).to_pylist()
            lp.unlink(missing_ok=True)

        val_ro_rows: list[dict[str, Any]] = []
        val_ro_file = f"{prefix}/eval/val_ro.parquet"
        if val_ro_file in files:
            lp = Path(hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename=val_ro_file, local_dir=str(tmp_dir)))
            if "eval/val_ro.parquet" in manifest_files:
                if _sha256_file(lp) != manifest_files["eval/val_ro.parquet"].get("sha256"):
                    checksum_failures.append("eval/val_ro.parquet")
            val_ro_rows = pq.read_table(lp).to_pylist()
            lp.unlink(missing_ok=True)

        report = run_qa_audit_on_iterables(
            en_rows_iter=_stream_hf_parquet_shards(args.hf_repo, en_shards, prefix, tmp_dir, manifest_files, checksum_failures),
            ro_rows_iter=_stream_hf_parquet_shards(args.hf_repo, ro_shards, prefix, tmp_dir, manifest_files, checksum_failures),
            val_en_rows=val_en_rows or None,
            val_ro_rows=val_ro_rows or None,
            expected_en_min=expected_en_min,
            expected_ro_min=expected_ro_min,
            expected_val_en_min=expected_val_en_min,
            expected_val_ro_min=expected_val_ro_min,
            noise_sample_n=20_000,
            seed=123,
        )
        report["manifest_check"] = {
            "manifest_present": bool(manifest),
            "checksum_failures": checksum_failures,
            "passed": len(checksum_failures) == 0,
        }
        if checksum_failures:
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
