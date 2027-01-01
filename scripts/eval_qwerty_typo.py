#!/usr/bin/env python3
"""Standalone Zero-Leak Evaluator for trained Sumire QWERTY checkpoints (`.pt` or `KTV4` INT8 `.bin`).

Evaluates on:
  - Held-out Gold EN 300 + Gold RO 300
  - Public real human English typo benchmark (`jhu-clsp/jfleg` test)
  - Official Japanese benchmarks (AJIMEE v1 / AJIMEE v2 overall, dev, test / Anthy)
    for 3-style (Hepburn / Kunrei / Mobile-mixed) clean Romaji FPR & kana non-degradation
  - Optional real Sumire smartphone QWERTY keylog JSONL

Can fetch a checkpoint directly from Hugging Face Model Repo (`--hf-model-repo` + `--hf-model-prefix`)
into a temporary directory so local Mac SSD usage stays 0 GB!
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwerty_typo.evaluator import (
    attach_deterministic_qwerty_spatial,
    evaluate_cases_ktv4_int8,
    evaluate_cases_production_pytorch,
    evaluate_cases_pytorch,
    fetch_clean_v2_ro_phone_test_cases,
    fetch_jfleg_test_cases,
    fetch_jwtdv2_ro_test_cases,
    fetch_real_phone_en_test_cases,
    load_custom_eval_jsonl,
    load_official_ajimee_splits,
    load_official_anthy_cases,
    strip_error_examples,
)
from qwerty_typo.gold_benchmark import build_gold_en_300, build_gold_ro_300
from qwerty_typo.model import KTV4Int8NumpyRunner, QwertyTypoV4Model, resolve_decoder_params
from qwerty_typo.resources import load_en_clean_lexicon
from qwerty_typo.vocab import BOS_EN_TOKEN, CHAR_TO_ID, MAX_SEQ_LEN_RO, MAX_SEQ_LEN_RO_V5, VALID_TASKS


def _load_model_from_pt(pt_path: Path, device: torch.device) -> tuple[QwertyTypoV4Model, dict[str, Any]]:
    ckpt = torch.load(pt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = QwertyTypoV4Model(
        vocab_size=int(cfg["vocab_size"]),
        num_tags=int(cfg["num_tags"]),
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        num_layers=int(cfg["num_layers"]),
        d_ff=int(cfg["d_ff"]),
        max_len=int(cfg["max_len"]),
        dropout=0.0,
        pad_id=int(cfg["pad_id"]),
        task=str(cfg.get("task", "unified")),
        spatial_feat_dim=int(cfg.get("spatial_feat_dim", 0)),
        max_left_ctx_chars=int(cfg.get("max_left_ctx_chars", 0)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Sumire QWERTY model on Gold, JFLEG, sealed phone EN, and official AJIMEE/Anthy.")
    p.add_argument("--task", type=str, default="auto", choices=["auto", *VALID_TASKS])
    p.add_argument("--pt", type=Path, default=None, help="Local best_model.pt checkpoint")
    p.add_argument("--ktv4-bin", type=Path, default=None, help="Local KTV4 INT8 .bin file")
    p.add_argument("--hf-model-repo", type=str, default="", help="Optional HF model repo to pull best_model.pt/eval_report.json")
    p.add_argument("--hf-model-prefix", type=str, default="pilot_v1")
    p.add_argument("--tau-en", type=float, default=0.0, help="<=0 uses tau_en from eval_report.json or 0.80")
    p.add_argument("--tau-ro", type=float, default=0.0, help="<=0 uses tau_ro from eval_report.json or 0.80")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--no-bf16", action="store_true", help="Disable CUDA BF16 autocast")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--skip-jfleg", action="store_true")
    p.add_argument("--skip-real-phone-en", action="store_true")
    p.add_argument("--skip-jwtdv2", action="store_true")
    p.add_argument("--skip-clean-v2-ro", action="store_true")
    p.add_argument("--no-production-decoder", action="store_true", help="Skip Production Runtime Decoder metrics")
    p.add_argument("--ajimee-v2-dir", type=Path, default=None, help="Path containing legacy_v1.json, evaluation_items.json, dev.json, test.json")
    p.add_argument("--anthy-jsonl", type=Path, default=None, help="Path to anthy.jsonl")
    p.add_argument("--ro-real-keylog-jsonl", type=Path, default=None)
    p.add_argument("--en-real-keylog-jsonl", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    tmp_dir = Path(tempfile.mkdtemp(prefix="sumire_qwerty_eval_"))
    try:
        pt_path = args.pt
        ktv4_path = args.ktv4_bin
        tau_en = args.tau_en
        tau_ro = args.tau_ro
        dp_en_loaded: dict[str, Any] | None = None
        dp_ro_loaded: dict[str, Any] | None = None
        task = args.task
        hf_token = os.environ.get("HF_TOKEN", "").strip() or None

        def _ingest_meta(meta: dict[str, Any]) -> None:
            nonlocal task, tau_en, tau_ro, dp_en_loaded, dp_ro_loaded
            if task == "auto" and meta.get("task") in VALID_TASKS:
                task = str(meta["task"])
            if isinstance(meta.get("decoder_params_en"), dict):
                dp_en_loaded = dict(meta["decoder_params_en"])
            if isinstance(meta.get("decoder_params_ro"), dict):
                dp_ro_loaded = dict(meta["decoder_params_ro"])
            if tau_en <= 0 and meta.get("tau_en") is not None:
                tau_en = float(meta["tau_en"])
            if tau_ro <= 0 and meta.get("tau_ro") is not None:
                tau_ro = float(meta["tau_ro"])

        if args.hf_model_repo and pt_path is None and ktv4_path is None:
            from huggingface_hub import hf_hub_download

            pfx = args.hf_model_prefix.strip("/")
            prefix_slash = f"{pfx}/" if pfx else ""
            pt_path = Path(
                hf_hub_download(args.hf_model_repo, repo_type="model", filename=f"{prefix_slash}best_model.pt", local_dir=str(tmp_dir), token=hf_token)
            )
            for meta_fn in ("eval_report.json", "config.json"):
                try:
                    mp = Path(
                        hf_hub_download(args.hf_model_repo, repo_type="model", filename=f"{prefix_slash}{meta_fn}", local_dir=str(tmp_dir), token=hf_token)
                    )
                    _ingest_meta(json.loads(mp.read_text(encoding="utf-8")))
                except Exception:
                    pass
        else:
            ref_path = pt_path if pt_path is not None else ktv4_path
            if ref_path is not None:
                for meta_fn in ("eval_report.json", "config.json"):
                    mp = ref_path.parent / meta_fn
                    if mp.is_file():
                        try:
                            _ingest_meta(json.loads(mp.read_text(encoding="utf-8")))
                        except Exception:
                            pass

        if pt_path is None and ktv4_path is None:
            raise RuntimeError("Provide one of --pt, --ktv4-bin, or --hf-model-repo")

        if args.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        else:
            device = torch.device(args.device)
        # Keep FP32 on MPS/CPU for 0.0000 logit drift parity against CPU reference; BF16 on CUDA.
        use_bf16 = (device.type == "cuda") and (not args.no_bf16)

        model = None
        runner = None
        if pt_path is not None:
            model, cfg = _load_model_from_pt(pt_path, device)
            _ingest_meta(cfg)
            backend = f"pytorch:{device.type} (bf16={use_bf16}, task={task}, params={cfg['num_params']:,})"
        else:
            assert ktv4_path is not None
            runner = KTV4Int8NumpyRunner(ktv4_path)
            if task == "auto":
                if runner.bos_id == CHAR_TO_ID[BOS_EN_TOKEN]:
                    task = "en"
                elif runner.spatial_feat_dim > 0 or runner.max_len in (MAX_SEQ_LEN_RO, MAX_SEQ_LEN_RO_V5):
                    task = "ro"
                else:
                    task = "unified"
            backend = (
                f"{runner.format}_int8:{ktv4_path.name} "
                f"(task={task}, bos_id={runner.bos_id}, max_len={runner.max_len}, spatial_feat_dim={runner.spatial_feat_dim})"
            )

        def _build_dp(mode: str, loaded: dict[str, Any] | None, override_tau: float) -> dict[str, float]:
            if override_tau > 0:
                if loaded is not None and abs(float(loaded.get("tau", -1.0)) - override_tau) < 1e-6:
                    return resolve_decoder_params(
                        mode=mode,
                        tau=float(loaded["tau"]),
                        max_keep_prob=float(loaded["max_keep_prob"]) if loaded.get("max_keep_prob") is not None else None,
                        del_tau=float(loaded["del_tau"]) if loaded.get("del_tau") is not None else None,
                        two_axis_max_keep=float(loaded.get("two_axis_max_keep", 0.04)),
                        two_axis_min_top1=float(loaded.get("two_axis_min_top1", 0.38)),
                    )
                return resolve_decoder_params(mode=mode, tau=override_tau)
            if loaded is not None and loaded.get("tau") is not None:
                return resolve_decoder_params(
                    mode=mode,
                    tau=float(loaded["tau"]),
                    max_keep_prob=float(loaded["max_keep_prob"]) if loaded.get("max_keep_prob") is not None else None,
                    del_tau=float(loaded["del_tau"]) if loaded.get("del_tau") is not None else None,
                    two_axis_max_keep=float(loaded.get("two_axis_max_keep", 0.04)),
                    two_axis_min_top1=float(loaded.get("two_axis_min_top1", 0.38)),
                )
            return resolve_decoder_params(mode=mode, tau=0.80)

        dp_en = _build_dp("en", dp_en_loaded, tau_en)
        dp_ro = _build_dp("ro", dp_ro_loaded, tau_ro)
        tau_en = dp_en["tau"]
        tau_ro = dp_ro["tau"]

        need_en = task in ("en", "unified")
        need_ro = task in ("ro", "unified")

        def _eval(cases: list[dict[str, Any]], mode: str, compute_top3: bool = True) -> dict[str, Any]:
            dp = dp_en if mode == "en" else dp_ro
            if model is not None:
                return evaluate_cases_pytorch(
                    model,
                    cases,
                    mode=mode,
                    device=device,
                    tau=dp["tau"],
                    max_keep_prob=dp["max_keep_prob"],
                    del_tau=dp["del_tau"],
                    two_axis_max_keep=dp["two_axis_max_keep"],
                    two_axis_min_top1=dp["two_axis_min_top1"],
                    batch_size=args.batch_size,
                    use_bf16=use_bf16,
                    compute_top3=compute_top3,
                )
            assert runner is not None
            return evaluate_cases_ktv4_int8(
                runner,
                cases,
                mode=mode,
                tau=dp["tau"],
                max_keep_prob=dp["max_keep_prob"],
                del_tau=dp["del_tau"],
                two_axis_max_keep=dp["two_axis_max_keep"],
                two_axis_min_top1=dp["two_axis_min_top1"],
            )

        report: dict[str, Any] = {
            "task": task,
            "backend": backend,
            "tau_en": tau_en if need_en else None,
            "tau_ro": tau_ro if need_ro else None,
            "decoder_params_en": dp_en if need_en else None,
            "decoder_params_ro": dp_ro if need_ro else None,
        }

        if need_en:
            is_en_spatial = (
                (model is not None and int(getattr(model, "spatial_feat_dim", 0)) > 0)
                or (runner is not None and int(getattr(runner, "spatial_feat_dim", 0)) > 0)
            )
            clean_en_vocab, _, _ = load_en_clean_lexicon()
            en_prefix_set = frozenset(w[:k] for w in clean_en_vocab for k in range(3, len(w)))
            gold_en = build_gold_en_300()
            report["gold_en_300"] = strip_error_examples(_eval(gold_en, "en"))
            if is_en_spatial:
                gold_en_sp = attach_deterministic_qwerty_spatial(gold_en, seed=202605)
                report["gold_en_300_spatial"] = strip_error_examples(_eval(gold_en_sp, "en"))
                if model is not None and not args.no_production_decoder:
                    report["gold_en_300_spatial_prod"] = strip_error_examples(
                        evaluate_cases_production_pytorch(
                            model, gold_en_sp, mode="en", device=device, decoder_params=dp_en,
                            clean_en_vocab=clean_en_vocab, en_prefix_set=en_prefix_set, batch_size=args.batch_size, use_bf16=use_bf16,
                        )
                    )
            if model is not None and not args.no_production_decoder:
                report["gold_en_300_prod"] = strip_error_examples(
                    evaluate_cases_production_pytorch(
                        model, gold_en, mode="en", device=device, decoder_params=dp_en,
                        clean_en_vocab=clean_en_vocab, en_prefix_set=en_prefix_set, batch_size=args.batch_size, use_bf16=use_bf16,
                    )
                )
            if not args.skip_jfleg:
                jfleg_cases = fetch_jfleg_test_cases(clean_en_vocab)
                report["jfleg_real_en"] = strip_error_examples(_eval(jfleg_cases, "en"))
                if model is not None and not args.no_production_decoder:
                    report["jfleg_real_en_prod"] = strip_error_examples(
                        evaluate_cases_production_pytorch(
                            model, jfleg_cases, mode="en", device=device, decoder_params=dp_en,
                            clean_en_vocab=clean_en_vocab, en_prefix_set=en_prefix_set, batch_size=args.batch_size, use_bf16=use_bf16,
                        )
                    )
            if not args.skip_real_phone_en:
                try:
                    phone_cases = fetch_real_phone_en_test_cases(clean_en_vocab, token=hf_token)
                    report["real_phone_en_sealed"] = strip_error_examples(_eval(phone_cases, "en"))
                    if model is not None and not args.no_production_decoder:
                        report["real_phone_en_sealed_prod"] = strip_error_examples(
                            evaluate_cases_production_pytorch(
                                model, phone_cases, mode="en", device=device, decoder_params=dp_en,
                                clean_en_vocab=clean_en_vocab, en_prefix_set=en_prefix_set, batch_size=args.batch_size, use_bf16=use_bf16,
                            )
                        )
                    if is_en_spatial:
                        phone_sp = attach_deterministic_qwerty_spatial(phone_cases, seed=202607)
                        report["real_phone_en_sealed_spatial"] = strip_error_examples(_eval(phone_sp, "en"))
                        if model is not None and not args.no_production_decoder:
                            report["real_phone_en_sealed_spatial_prod"] = strip_error_examples(
                                evaluate_cases_production_pytorch(
                                    model, phone_sp, mode="en", device=device, decoder_params=dp_en,
                                    clean_en_vocab=clean_en_vocab, en_prefix_set=en_prefix_set, batch_size=args.batch_size, use_bf16=use_bf16,
                                )
                            )
                except Exception as exc:
                    report["real_phone_en_sealed"] = {"error": str(exc)}
            if args.en_real_keylog_jsonl is not None and args.en_real_keylog_jsonl.is_file():
                report["real_mobile_keylog_en"] = strip_error_examples(_eval(load_custom_eval_jsonl(args.en_real_keylog_jsonl, "en"), "en"))

        if need_ro:
            is_ro_spatial = (
                (model is not None and int(getattr(model, "spatial_feat_dim", 0)) > 0)
                or (runner is not None and int(getattr(runner, "spatial_feat_dim", 0)) > 0)
            )
            gold_ro = build_gold_ro_300()
            report["gold_ro_300"] = strip_error_examples(_eval(gold_ro, "ro"))
            if is_ro_spatial:
                report["gold_ro_300_spatial"] = strip_error_examples(
                    _eval(attach_deterministic_qwerty_spatial(gold_ro, seed=202605), "ro")
                )
            if model is not None and not args.no_production_decoder:
                report["gold_ro_300_prod"] = strip_error_examples(
                    evaluate_cases_production_pytorch(
                        model, gold_ro, mode="ro", device=device, decoder_params=dp_ro,
                        batch_size=args.batch_size, use_bf16=use_bf16,
                    )
                )
            if not args.skip_jwtdv2:
                try:
                    jw_cases = fetch_jwtdv2_ro_test_cases()
                    report["jwtdv2_ro_test"] = strip_error_examples(_eval(jw_cases, "ro"))
                    if model is not None and not args.no_production_decoder:
                        report["jwtdv2_ro_test_prod"] = strip_error_examples(
                            evaluate_cases_production_pytorch(
                                model, jw_cases, mode="ro", device=device, decoder_params=dp_ro,
                                batch_size=args.batch_size, use_bf16=use_bf16,
                            )
                        )
                except Exception as exc:
                    report["jwtdv2_ro_test"] = {"error": str(exc)}
            if not args.skip_clean_v2_ro:
                try:
                    c2_ro_cases = fetch_clean_v2_ro_phone_test_cases(token=hf_token)
                    report["clean_v2_ro_phone_sealed"] = strip_error_examples(_eval(c2_ro_cases, "ro"))
                    if is_ro_spatial:
                        report["clean_v2_ro_phone_sealed_spatial"] = strip_error_examples(
                            _eval(attach_deterministic_qwerty_spatial(c2_ro_cases, seed=202607), "ro")
                        )
                    if model is not None and not args.no_production_decoder:
                        report["clean_v2_ro_phone_sealed_prod"] = strip_error_examples(
                            evaluate_cases_production_pytorch(
                                model, c2_ro_cases, mode="ro", device=device, decoder_params=dp_ro,
                                batch_size=args.batch_size, use_bf16=use_bf16,
                            )
                        )
                except Exception as exc:
                    report["clean_v2_ro_phone_sealed"] = {"error": str(exc)}
            official_ja: dict[str, Any] = {}
            official_ja_prod: dict[str, Any] = {}
            if args.ajimee_v2_dir is not None:
                for sname, scases in load_official_ajimee_splits(args.ajimee_v2_dir).items():
                    if scases:
                        official_ja[sname] = strip_error_examples(_eval(scases, "ro", compute_top3=False))
                        if model is not None and not args.no_production_decoder:
                            official_ja_prod[sname] = strip_error_examples(
                                evaluate_cases_production_pytorch(
                                    model, scases, mode="ro", device=device, decoder_params=dp_ro,
                                    batch_size=args.batch_size, use_bf16=use_bf16,
                                )
                            )
            if args.anthy_jsonl is not None:
                anthy_cases = load_official_anthy_cases(args.anthy_jsonl)
                if anthy_cases:
                    official_ja["anthy"] = strip_error_examples(_eval(anthy_cases, "ro", compute_top3=False))
                    if model is not None and not args.no_production_decoder:
                        official_ja_prod["anthy"] = strip_error_examples(
                            evaluate_cases_production_pytorch(
                                model, anthy_cases, mode="ro", device=device, decoder_params=dp_ro,
                                batch_size=args.batch_size, use_bf16=use_bf16,
                            )
                        )
            if official_ja:
                report["official_ja_benchmarks"] = official_ja
            if official_ja_prod:
                report["official_ja_benchmarks_prod"] = official_ja_prod
            if args.ro_real_keylog_jsonl is not None and args.ro_real_keylog_jsonl.is_file():
                report["real_mobile_keylog_ro"] = strip_error_examples(_eval(load_custom_eval_jsonl(args.ro_real_keylog_jsonl, "ro"), "ro"))

        txt = json.dumps(report, ensure_ascii=False, indent=2)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(txt, encoding="utf-8")
        print(txt)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
