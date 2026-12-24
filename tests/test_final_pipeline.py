"""Local CPU-only Unit & Integration Tests for ViAdv-NLP Final Patch (No GPU / No HF Downloads)."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_paper_artifacts import build_all_artifacts
from scripts.eval_natural_noisy_subset import detect_natural_noise_categories, run_natural_noisy_eval
from scripts.eval_rq4_matched500 import run_matched500_eval
from scripts.evidence_annotation_kit import cmd_merge_pack
from scripts.preflight_ec2_check import validate_shell_cli_flags
from scripts.train import assert_finite_loss, resolve_effective_precision
from src.baselines.text_normalizer import ClassicalVietnameseNormalizer
from src.data.dataset import ViAdvDataset
from src.eval.metrics import compute_corpus_evidence_iou, compute_evidence_iou
from src.models.evidence_robust_model import encode_words_with_alignment
from src.transforms.vi_adversarial import ViAdversarialTransformer


class _MockTokenizer:
    cls_token_id = 0
    sep_token_id = 2
    pad_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False):
        return [10 + (abs(hash(ch)) % 500) for ch in text.strip()] or [10]


class TestViAdvFinalPipeline(unittest.TestCase):
    def test_videberta_auto_fp32_guard_and_finite_loss(self) -> None:
        self.assertEqual(resolve_effective_precision("Fsoft-AIC/videberta-base", "bf16"), ("fp32", True))
        self.assertEqual(resolve_effective_precision("microsoft/deberta-v3-base", "fp16"), ("fp32", True))
        self.assertEqual(resolve_effective_precision("Fsoft-AIC/videberta-base", "fp32"), ("fp32", False))
        self.assertEqual(resolve_effective_precision("vinai/phobert-base-v2", "bf16"), ("bf16", False))

        assert_finite_loss(torch.tensor(0.42), epoch=1, step=1)
        with self.assertRaises(RuntimeError):
            assert_finite_loss(torch.tensor(float("nan")), epoch=1, step=2)
        with self.assertRaises(RuntimeError):
            assert_finite_loss(torch.tensor(float("inf")), epoch=1, step=3)

    def test_strict_holdout_zero_obfuscation_leakage(self) -> None:
        t = ViAdversarialTransformer(seed=42, profile="train", excluded_transforms=["obfuscation_leetspeak"])
        with self.assertRaises(ValueError):
            t.transform_aligned("bọn này quá tệ", method="obfuscation_leetspeak", severity=2)

        sample = "bạn ơi hôm nay trời đẹp lắm nhưng bài giảng hơi nhanh"
        for sev in (1, 2, 3):
            for _ in range(15):
                res = t.transform_aligned(sample, method="compound_attack", severity=sev)
                for w in res.adv_words:
                    self.assertFalse(re.search(r"[431057@]", w), f"Leetspeak leaked in '{w}' (sev={sev})")
                    self.assertFalse(re.search(r"[._\-*/]", w), f"Separator obfuscation leaked in '{w}' (sev={sev})")
                    self.assertFalse(re.search(r"(.)\1{2,}", w), f"Elongation leaked in '{w}' (sev={sev})")

        ds = ViAdvDataset(
            [{"id": "1", "text": sample, "label": 0, "evidence": []}],
            tokenizer=_MockTokenizer(),
            is_train=True,
            use_adv_view=True,
            allowed_transforms=[m for m in ViAdversarialTransformer.METHODS if m != "obfuscation_leetspeak"],
            excluded_transforms=["obfuscation_leetspeak"],
        )
        self.assertIn("obfuscation_leetspeak", ds.transformer.excluded_transforms)
        self.assertNotIn("obfuscation_leetspeak", ds.allowed_transforms)

    def test_rulenorm_and_word_alignment(self) -> None:
        norm = ClassicalVietnameseNormalizer()
        out = norm.normalize("ng00 r.á.c ch33t ko đc")
        self.assertIn("ngu", out)
        self.assertIn("rác", out)
        self.assertIn("không", out)
        self.assertIn("được", out)

        enc = encode_words_with_alignment(_MockTokenizer(), out.split(), max_length=64)
        self.assertEqual(enc["word_ids"][0], -1)
        self.assertEqual(enc["word_ids"][-1], -1)
        self.assertEqual(len(enc["input_ids"]), len(enc["word_ids"]))

    def test_rq4_matched500_alignment_collapse_and_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs" / "vihsd"
            clean_path = root / "vihsd_test.jsonl"
            out_dir = root / "out"

            n_full = 600
            n_match = 500
            y_full = [i % 3 for i in range(n_full)]
            with open(clean_path, "w", encoding="utf-8") as f:
                for i, y in enumerate(y_full):
                    f.write(json.dumps({"id": f"id_{i}", "text": f"mẫu câu số {i}", "label": y, "evidence": []}) + "\n")

            def _make_run(name: str, eval_file: str, n: int, pred_fn, lat_ms: float) -> None:
                rdir = runs_dir / name
                rdir.mkdir(parents=True, exist_ok=True)
                preds_dict = {}
                adv_dict = {}
                splits = ["clean", "diacritic_drop_s3", "diacritic_swap_s3", "teencode_phonetic_s3", "obfuscation_leetspeak_s3", "compound_attack_s3"]
                for sp in splits:
                    yt = y_full[:n]
                    yp = [pred_fn(i, y, sp) for i, y in enumerate(yt)]
                    preds_dict[sp] = {"y_true": yt, "y_pred": yp}
                    if sp != "clean":
                        adv_dict[sp] = {"macro_f1": 0.65}
                ej = rdir / eval_file
                pj = ej.with_name(ej.stem + "_predictions.json")
                ej.write_text(json.dumps({
                    "num_test_samples": n,
                    "clean": {"macro_f1": 0.75},
                    "adversarial": adv_dict,
                    "latency": {"ms_per_sample": lat_ms, "end_to_end_ms_per_sample": lat_ms},
                }), encoding="utf-8")
                pj.write_text(json.dumps(preds_dict), encoding="utf-8")

            _make_run("phobert_standard_s42", "eval_results.json", n_full, lambda i, y, sp: y if i % 4 != 0 else (y + 1) % 3, 5.0)
            _make_run("phobert_standard_s42", "eval_results_seq2seq_norm.json", n_full, lambda i, y, sp: y if i % 3 != 0 else (y + 1) % 3, 5.0)
            _make_run("phobert_standard_s42", "eval_results_llm_norm.json", n_match, lambda i, y, sp: y if i % 3 != 0 else (y + 1) % 3, 5.0)
            _make_run("phobert_evidence_robust_s42", "eval_results.json", n_full, lambda i, y, sp: y if i % 10 != 0 else (y + 1) % 3, 6.0)
            _make_run("phobert_evidence_robust_s42", "eval_results_rulenorm.json", n_full, lambda i, y, sp: y if i % 12 != 0 else (y + 1) % 3, 6.2)

            s2s_lat = root / "s2s_lat.json"
            s2s_lat.write_text(json.dumps({"ms_per_sample": {"compound_attack_s3": 35.0}}), encoding="utf-8")
            llm_lat = root / "llm_lat.json"
            llm_lat.write_text(json.dumps({"ms_per_sample": {"compound_attack_s3": 120.0}}), encoding="utf-8")

            res = run_matched500_eval(
                runs_dir=runs_dir,
                clean_test_path=clean_path,
                seq2seq_latency_json=s2s_lat,
                llm_norm_latency_json=llm_lat,
                n_samples=n_match,
                bootstrap_resamples=100,
                seed=42,
                out_dir=out_dir,
            )
            self.assertEqual(res["n_eval"], 500)
            self.assertEqual(len(res["rows"]), 5)
            self.assertIn("EvidRobust s42__vs__+LLM-Norm Qwen2.5", res["significance"])
            sig = res["significance"]["EvidRobust s42__vs__+LLM-Norm Qwen2.5"]["pooled_s3"]
            self.assertIn("delta", sig)
            self.assertIn("p_value", sig)
            self.assertIn("ci_95", sig)
            self.assertGreater(sig["delta"], 0.0)

            # Test y_true mismatch raises AssertionError
            bad_pred_path = runs_dir / "phobert_standard_s42" / "eval_results_predictions.json"
            bad_p = json.loads(bad_pred_path.read_text(encoding="utf-8"))
            bad_p["clean"]["y_true"][0] = (bad_p["clean"]["y_true"][0] + 1) % 3
            bad_pred_path.write_text(json.dumps(bad_p), encoding="utf-8")
            with self.assertRaises(AssertionError):
                run_matched500_eval(runs_dir=runs_dir, clean_test_path=clean_path, n_samples=n_match, bootstrap_resamples=50)

            # Restore y_true and verify collapse detection excludes collapsed system
            bad_p["clean"]["y_true"][0] = y_full[0]
            bad_p["clean"]["y_pred"] = [0] * n_full
            bad_pred_path.write_text(json.dumps(bad_p), encoding="utf-8")
            res2 = run_matched500_eval(runs_dir=runs_dir, clean_test_path=clean_path, n_samples=n_match, bootstrap_resamples=50)
            self.assertEqual(len(res2["excluded"]), 1)

    def test_natural_noisy_subset_rules_and_eval(self) -> None:
        self.assertIn("no_diacritics", detect_natural_noise_categories("san pham nay dung rat tot luon"))
        self.assertIn("teencode", detect_natural_noise_categories("bọn này ngu quá ko biết j"))
        self.assertIn("obfuscation_elongation", detect_natural_noise_categories("đồ r.á.c ch3t nguuu"))
        self.assertEqual(detect_natural_noise_categories("Sản phẩm dùng rất tốt, giao hàng nhanh."), [])
        self.assertEqual(detect_natural_noise_categories("Mua 2k sản phẩm iphone15 4g"), [])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs" / "vihsd"
            clean_path = root / "vihsd_test.jsonl"
            out_dir = root / "out"

            recs = [
                {"id": "1", "text": "san pham nay dung rat tot", "label": 0},
                {"id": "2", "text": "bọn này ngu quá ko biết gì", "label": 1},
                {"id": "3", "text": "đồ r.á.c lừa đảo nguuu", "label": 2},
                {"id": "4", "text": "Sản phẩm dùng rất tốt, cảm ơn shop.", "label": 0},
                {"id": "5", "text": "Chất lượng quá tệ hại và thất vọng.", "label": 1},
                {"id": "6", "text": "Thật sự rất bức xúc với thái độ.", "label": 2},
            ]
            with open(clean_path, "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            yt = [r["label"] for r in recs]
            for rname, yp in [("phobert_standard_s42", [0, 0, 1, 0, 1, 2]), ("phobert_evidence_robust_s42", [0, 1, 2, 0, 1, 2])]:
                rdir = runs_dir / rname
                rdir.mkdir(parents=True, exist_ok=True)
                (rdir / "eval_results_predictions.json").write_text(
                    json.dumps({"clean": {"y_true": yt, "y_pred": yp}}), encoding="utf-8"
                )

            res = run_natural_noisy_eval(runs_dir, clean_path, bootstrap_resamples=100, seed=42, out_dir=out_dir)
            self.assertEqual(res["stats"]["natural_noisy_count"], 3)
            self.assertEqual(res["stats"]["standard_clean_count"], 3)
            self.assertEqual(len(res["rows"]), 2)
            self.assertTrue((out_dir / "natural_noisy_samples20.jsonl").exists())
            self.assertTrue((out_dir / "natural_noisy_subgroup_analysis.json").exists())
            self.assertTrue((out_dir / "table_natural_noisy_subgroups.tex").exists())

    def test_evidence_annotation_merge_pack_and_iou(self) -> None:
        self.assertAlmostEqual(compute_evidence_iou(["ngu quá"], ["ngu", "quá."]), 1.0)
        iou_corp = compute_corpus_evidence_iou([[], ["ngu quá"]], [[], ["ngu", "quá."]])
        self.assertAlmostEqual(iou_corp["evidence_iou_positive"], 1.0)
        self.assertEqual(iou_corp["num_positive_samples"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a1 = root / "a1.csv"
            a2 = root / "a2.csv"
            non = root / "non.csv"
            out_dir = root / "gold"

            with open(a1, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["id", "dataset", "label", "label_meaning", "text", "annotator1_spans"])
                w.writeheader()
                w.writerow({"id": "1", "dataset": "vihsd", "label": "0", "label_meaning": "0", "text": "tốt lắm", "annotator1_spans": "tốt"})
                w.writerow({"id": "2", "dataset": "vihsd", "label": "1", "label_meaning": "1", "text": "bọn ngu quá", "annotator1_spans": "ngu"})

            with open(a2, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["id", "dataset", "label", "label_meaning", "text", "annotator2_spans"])
                w.writeheader()
                w.writerow({"id": "1", "dataset": "vihsd", "label": "0", "label_meaning": "0", "text": "tốt lắm", "annotator2_spans": ""})
                w.writerow({"id": "2", "dataset": "vihsd", "label": "1", "label_meaning": "1", "text": "bọn ngu quá", "annotator2_spans": "ngu"})

            with open(non, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["id", "dataset", "label", "label_meaning", "text", "llm_draft_spans", "annotator1_spans"])
                w.writeheader()
                w.writerow({"id": "3", "dataset": "vihsd", "label": "2", "label_meaning": "2", "text": "đồ rác", "llm_draft_spans": "rác", "annotator1_spans": ""})

            cmd_merge_pack(argparse.Namespace(
                a1_iaa=str(a1), a2_iaa=str(a2), non_iaa=str(non),
                adjudicated_csv=None, out_dir=str(out_dir),
                build_adv_dir=None, severities=[2, 3], seed=42,
            ))
            gold_rows = [json.loads(line) for line in (out_dir / "vihsd_gold_test.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(gold_rows[0]["evidence"], [])  # Class-0 forced empty!
            self.assertEqual(gold_rows[1]["evidence"], ["ngu"])
            self.assertEqual(gold_rows[2]["evidence"], ["rác"])
            self.assertTrue((out_dir / "iaa_100_report.json").exists())

    def test_build_paper_artifacts_quarantine_and_seed2026_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            data_dir = root / "data"
            out_dir = root / "results_paper_ready"
            (data_dir / "raw").mkdir(parents=True, exist_ok=True)
            (data_dir / "raw" / "vihsd_test.jsonl").write_text(
                "\n".join(json.dumps({"id": str(i), "text": f"câu test số {i}", "label": i % 3}) for i in range(6)) + "\n",
                encoding="utf-8",
            )

            def _write_run(ds: str, name: str, hist=None, collapse: bool = False, strict: bool = False) -> None:
                rdir = runs_dir / ds / name
                rdir.mkdir(parents=True, exist_ok=True)
                if hist is not None:
                    (rdir / "train_history.json").write_text(json.dumps(hist), encoding="utf-8")
                (rdir / "train_config.json").write_text(json.dumps({
                    "strict_holdout": strict,
                    "excluded_transforms": ["obfuscation_leetspeak"] if strict else [],
                }), encoding="utf-8")
                yt = [i % 3 for i in range(6)]
                yp = [0] * 6 if collapse else yt
                (rdir / "eval_results.json").write_text(json.dumps({
                    "num_test_samples": 6,
                    "clean": {"macro_f1": 0.80, "faithfulness": {"comprehensiveness": 0.3, "sufficiency": 0.1}},
                    "adversarial": {"compound_attack_s3": {"macro_f1": 0.72, "delta_f1": 0.08, "benign_adversarial": {"benign_fpr_adv": 0.05}}},
                    "latency": {"ms_per_sample": 5.0, "end_to_end_ms_per_sample": 5.5},
                }), encoding="utf-8")
                (rdir / "eval_results_predictions.json").write_text(
                    json.dumps({"clean": {"y_true": yt, "y_pred": yp}}), encoding="utf-8"
                )

            _write_run("vihsd", "phobert_evidence_robust_s42", hist=[
                {"epoch": 1, "train_losses": {"loss": 0.8}, "dev_clean": {"macro_f1": 0.78}, "dev_adv_compound_s2": {"macro_f1": 0.70}, "selection_score": 0.74},
                {"epoch": 2, "train_losses": {"loss": 0.5}, "dev_clean": {"macro_f1": 0.82}, "dev_adv_compound_s2": {"macro_f1": 0.76}, "selection_score": 0.79},
            ])
            _write_run("vihsd", "phobert_evidence_robust_s2026", hist=[
                {"epoch": 1, "train_losses": {"loss": 0.9}, "dev_clean": {"macro_f1": 0.75}, "dev_adv_compound_s2": {"macro_f1": 0.74}, "selection_score": 0.745},
                {"epoch": 2, "train_losses": {"loss": 0.5}, "dev_clean": {"macro_f1": 0.83}, "dev_adv_compound_s2": {"macro_f1": 0.65}, "selection_score": 0.74},
            ])
            _write_run("vihsd", "unseen_holdout_obfuscation_s42", strict=False)
            _write_run("vihsd", "unseen_holdout_obfuscation_strict_s42", strict=True)
            _write_run("vihsd", "videberta_broken_bf16_s42", collapse=True)

            res = build_all_artifacts(runs_dir, data_dir, out_dir, bootstrap_resamples=50)
            self.assertEqual(len(res["quarantined"]), 1)
            self.assertEqual(res["zero_lat_issues"], [])
            self.assertEqual(res["latex_issues"], [])
            self.assertEqual(len(res["audit_rows"]), 2)
            s2026_row = next(r for r in res["audit_rows"] if r["seed"] == 2026)
            self.assertEqual(s2026_row["selected_epoch"], 1)
            self.assertEqual(s2026_row["best_dev_clean_epoch"], 2)

            for fname in (
                "excluded_runs_report.json",
                "table_rq1_rq2_multiseed_vihsd.csv",
                "table_rq2_cross_dataset_backbone.csv",
                "table_rq2_unseen_holdout.csv",
                "table_rq3_ablation_faithfulness.csv",
                "seed2026_checkpoint_audit.csv",
                "verification_report.md",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing {fname}")

    def test_preflight_cli_flags_and_lf_line_endings(self) -> None:
        for name in ("run_ec2_final_all.sh", "run_gold_iou_eval.sh", "run_local_tests.sh", "run_ec2_package_b.sh"):
            sh_file = ROOT / "scripts" / name
            raw = sh_file.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF line ending found in {sh_file}")

        for name in ("run_ec2_final_all.sh", "run_ec2_package_b.sh"):
            errors = validate_shell_cli_flags(ROOT / "scripts" / name, ROOT)
            self.assertEqual(errors, [], f"CLI flag mismatches found in {name}: {errors}")

    def test_package_b_outspec_and_gated_rulenorm(self) -> None:
        import random
        from scripts.eval_package_b_extras import (
            GATE_POLICIES,
            apply_gated_predictions,
            apply_outspec_transform,
        )

        norm = ClassicalVietnameseNormalizer()
        s = "thằng ngu này viết bài quá tệ luôn"
        for key in ("homoglyph_s3", "slash_sep_s3", "sym_leet_s3", "char_perturb_s3"):
            pert = apply_outspec_transform(s, key, random.Random(42))
            self.assertNotEqual(pert, s, f"{key} produced no change")
            self.assertNotEqual(norm.normalize(pert), norm.normalize(s), f"{key} leaked into RuleNorm")

        texts = [
            "Sản phẩm dùng rất tốt.",       # clean -> keep raw
            "bọn này ngu ko biết gì",       # teencode only -> keep raw under both gates
            "san pham nay dung rat tot",    # no_diacritics -> trigger Gate A, keep raw under Gate B
            "đồ r.á.c ch3t nguuu",          # obfuscation -> trigger both gates
        ]
        raw_p = [0, 1, 2, 1]
        norm_p = [2, 0, 0, 2]
        g_a, trig_a = apply_gated_predictions(texts, raw_p, norm_p, GATE_POLICIES["gate_obf_or_nodiac"])
        g_b, trig_b = apply_gated_predictions(texts, raw_p, norm_p, GATE_POLICIES["gate_obf_only"])
        self.assertEqual(trig_a, 2)
        self.assertEqual(g_a, [0, 1, 0, 2])
        self.assertEqual(trig_b, 1)
        self.assertEqual(g_b, [0, 1, 2, 2])


if __name__ == "__main__":
    unittest.main()
