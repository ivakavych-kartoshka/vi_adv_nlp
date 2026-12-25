"""Package B Extended Evaluations for ViAdv-NLP:
  1) Out-of-Spec Obfuscation Benchmark (homoglyphs, slash separators, symbol leet, char swap/del)
  2) Post-hoc Gradient x Input ERASER Faithfulness on EvidenceGroundedClassifier
  3) Gated RuleNorm Evaluation on Natural Noisy Subset & Synthetic S3
  4) Qualitative Token-Level Rationale Examples (EvidRobust vs Standard)
  5) Seed-2026 min_checkpoint_epoch=2 Comparison vs original Ep1 checkpoint
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import _predict_with_word_scores, evaluate_faithfulness
from scripts.eval_natural_noisy_subset import detect_natural_noise_categories, filter_natural_noisy_records
from scripts.stat_significance import paired_bootstrap_cluster_f1, paired_bootstrap_f1
from src.baselines.text_normalizer import ClassicalVietnameseNormalizer
from src.data.dataset import ViAdvCollator, ViAdvDataset, load_jsonl
from src.eval.metrics import (
    compute_benign_adversarial_metrics,
    compute_classification_metrics,
    compute_robustness_drop,
)
from src.models.evidence_robust_model import EvidenceGroundedClassifier, pool_token_scores_to_words
from src.models.factory import StandardEncoderClassifier, build_model

# ---------------------------------------------------------------------------
# 1) Out-of-Spec Obfuscation Benchmark (strictly outside RuleNorm's spec)
# ---------------------------------------------------------------------------
import unicodedata

# Cyrillic/Unicode visual homoglyphs intentionally NOT in ClassicalVietnameseNormalizer._LEET_REVERSE
_HOMOGLYPH_MAP = {
    "a": "\u0430",  # Cyrillic small a
    "c": "\u0441",  # Cyrillic small es
    "d": "\u0501",  # Cyrillic small komi de
    "e": "\u0435",  # Cyrillic small ie
    "h": "\u04bb",  # Cyrillic small shha
    "i": "\u0456",  # Cyrillic small i
    "o": "\u043e",  # Cyrillic small o
    "p": "\u0440",  # Cyrillic small er
    "s": "\u0455",  # Cyrillic small dze
    "x": "\u0445",  # Cyrillic small ha
    "y": "\u0443",  # Cyrillic small u
}

# Symbol leet outside _LEET_REVERSE = "431057@"
_SYM_LEET_MAP = {
    "s": "$",
    "i": "!",
    "b": "8",
    "g": "9",
    "z": "2",
    "c": "(",
    "h": "#",
    "l": "|",
    "v": "^",
}

OUTSPEC_SPLITS: List[Tuple[str, str]] = [
    ("Homoglyph", "homoglyph_s3"),
    ("Slash-Sep", "slash_sep_s3"),
    ("Sym-Leet", "sym_leet_s3"),
    ("Char-Perturb", "char_perturb_s3"),
]


def _eligible_word_indices(words: List[str]) -> List[int]:
    return [i for i, w in enumerate(words) if sum(1 for ch in w if ch.isalpha()) >= 3]


def _base_ascii_and_marks(ch: str) -> Tuple[str, str]:
    decomp = unicodedata.normalize("NFD", ch)
    return decomp[0], decomp[1:]


def _perturb_homoglyph(word: str, rng: random.Random) -> str:
    chars = list(word)
    cand = [idx for idx, ch in enumerate(chars) if _base_ascii_and_marks(ch)[0].lower() in _HOMOGLYPH_MAP]
    if not cand:
        return word
    k = max(1, min(len(cand), 2))
    out = []
    chosen = set(rng.sample(cand, k))
    for idx, ch in enumerate(chars):
        if idx not in chosen:
            out.append(ch)
            continue
        base, marks = _base_ascii_and_marks(ch)
        repl = _HOMOGLYPH_MAP[base.lower()]
        repl = repl.upper() if base.isupper() else repl
        out.append(unicodedata.normalize("NFC", repl + marks))
    return "".join(out)


def _perturb_slash_sep(word: str, _rng: random.Random) -> str:
    if len(word) < 3 or not any(ch.isalpha() for ch in word):
        return word
    return "/".join(list(word))


def _perturb_sym_leet(word: str, rng: random.Random) -> str:
    chars = list(word)
    cand = [idx for idx, ch in enumerate(chars) if _base_ascii_and_marks(ch)[0].lower() in _SYM_LEET_MAP]
    if not cand:
        mid = len(word) // 2
        return word[:mid] + "~" + word[mid:]
    k = max(1, min(len(cand), 2))
    for idx in rng.sample(cand, k):
        base, _ = _base_ascii_and_marks(chars[idx])
        chars[idx] = _SYM_LEET_MAP[base.lower()]
    return "".join(chars)


def _perturb_char_swap_or_del(word: str, rng: random.Random) -> str:
    if len(word) < 4:
        return word
    chars = list(word)
    interior = list(range(1, len(chars) - 1))
    op = rng.choice(("swap", "delete", "insert"))
    if op == "swap" and len(chars) >= 4:
        i = rng.randint(0, len(chars) - 2)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
        return "".join(chars)
    if op == "delete" and interior:
        idx = rng.choice(interior)
        del chars[idx]
        return "".join(chars)
    # insert "'" inside word (not stripped by RuleNorm)
    idx = rng.choice(interior)
    chars.insert(idx, "'")
    return "".join(chars)


_OUTSPEC_FNS: Dict[str, Callable[[str, random.Random], str]] = {
    "homoglyph_s3": _perturb_homoglyph,
    "slash_sep_s3": _perturb_slash_sep,
    "sym_leet_s3": _perturb_sym_leet,
    "char_perturb_s3": _perturb_char_swap_or_del,
}


def apply_outspec_transform(text: str, method_key: str, rng: random.Random, word_ratio: float = 0.5) -> str:
    words = text.split()
    if not words:
        return text
    elig = _eligible_word_indices(words)
    if not elig:
        return text
    k = max(1, int(round(len(elig) * word_ratio)))
    chosen = set(rng.sample(elig, min(k, len(elig))))
    fn = _OUTSPEC_FNS[method_key]
    out_words = [fn(w, rng) if i in chosen else w for i, w in enumerate(words)]
    return " ".join(out_words)


def build_outspec_dataset(clean_test_path: Path, out_dir: Path, seed: int = 42) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_jsonl(clean_test_path)
    paths: Dict[str, Path] = {}
    for _, method_key in OUTSPEC_SPLITS:
        out_path = out_dir / f"vihsd_test_outspec_{method_key}.jsonl"
        rng = random.Random(seed + hash(method_key) % 10000)
        with open(out_path, "w", encoding="utf-8") as f:
            for idx, rec in enumerate(records):
                adv_text = apply_outspec_transform(rec["text"], method_key, rng, word_ratio=0.5)
                row = {
                    "id": rec.get("id", str(idx)),
                    "label": int(rec["label"]),
                    "text": rec["text"],
                    "clean_text": rec["text"],
                    "adv_text": adv_text,
                    "method": f"outspec_{method_key}",
                    "severity": 3,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths[method_key] = out_path
    return paths


def _load_checkpoint_model(ckpt_dir: Path, device: torch.device) -> Tuple[torch.nn.Module, Any, Dict[str, Any]]:
    with open(ckpt_dir / "train_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    backbone = cfg["backbone"]
    mode = cfg["mode"]
    num_labels = int(cfg["num_labels"])
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = build_model(mode, backbone, num_labels, dropout=float(cfg.get("dropout", 0.1))).to(device)
    state_dict = torch.load(ckpt_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, tokenizer, cfg


def run_outspec_benchmark(
    runs_dir: Path,
    clean_test_path: Path,
    outspec_data_dir: Path,
    out_dir: Path,
    batch_size: int = 64,
    bootstrap_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    split_paths = build_outspec_dataset(clean_test_path, outspec_data_dir, seed=seed)
    clean_records = load_jsonl(clean_test_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("PhoBERT Standard s42", runs_dir / "vihsd" / "phobert_standard_s42", False),
        ("PhoBERT AdvTrain s42", runs_dir / "vihsd" / "phobert_adv_train_s42", False),
        ("PhoBERT AdvTrain+RuleNorm s42", runs_dir / "vihsd" / "phobert_adv_train_s42", True),
        ("PhoBERT EvidRobust s42", runs_dir / "vihsd" / "phobert_evidence_robust_s42", False),
        ("PhoBERT EvidRobust+RuleNorm s42", runs_dir / "vihsd" / "phobert_evidence_robust_s42", True),
    ]

    model_cache: Dict[Path, Tuple[torch.nn.Module, Any, Dict[str, Any]]] = {}
    rows: List[Dict[str, Any]] = []
    preds_map: Dict[str, Dict[str, List[int]]] = {}
    y_true_ref = [int(r["label"]) for r in clean_records]

    for sys_name, ckpt_dir, use_norm in specs:
        if not (ckpt_dir / "best_model.pt").exists():
            continue
        if ckpt_dir not in model_cache:
            model_cache[ckpt_dir] = _load_checkpoint_model(ckpt_dir, device)
        model, tokenizer, cfg = model_cache[ckpt_dir]
        max_len = int(cfg.get("max_length", 256))
        use_wseg = bool(cfg.get("use_word_seg", False))
        normalizer = ClassicalVietnameseNormalizer() if use_norm else None
        collator = ViAdvCollator(pad_token_id=tokenizer.pad_token_id)

        clean_ds = ViAdvDataset(
            clean_records, tokenizer=tokenizer, max_length=max_len, is_train=False,
            use_adv_view=False, normalizer=normalizer, use_word_seg=use_wseg,
        )
        clean_loader = DataLoader(clean_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
        yt_c, yp_c, _, _, _ = _predict_with_word_scores(model, clean_loader, device, use_adv_input=False, need_word_scores=False)
        clean_m = compute_classification_metrics(yt_c, yp_c)
        clean_f1 = clean_m["macro_f1"]

        sys_preds: Dict[str, List[int]] = {"clean": yp_c}
        row: Dict[str, Any] = {
            "system": sys_name,
            "n_eval": len(yt_c),
            "Clean": round(clean_f1 * 100.0, 2),
        }
        adv_f1s: List[float] = []
        adv_fprs: List[float] = []

        for col_name, skey in OUTSPEC_SPLITS:
            adv_recs = load_jsonl(split_paths[skey])
            adv_ds = ViAdvDataset(
                adv_recs, tokenizer=tokenizer, max_length=max_len, is_train=False,
                use_adv_view=False, use_precomputed_adv=True, normalizer=normalizer, use_word_seg=use_wseg,
            )
            adv_loader = DataLoader(adv_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
            yt_a, yp_a, _, _, _ = _predict_with_word_scores(
                model, adv_loader, device, use_adv_input=(not use_norm), need_word_scores=False
            )
            sys_preds[skey] = yp_a
            cls_a = compute_classification_metrics(yt_a, yp_a)
            benign_a = compute_benign_adversarial_metrics(yt_a, yp_c, yp_a, clean_label=0)
            row[col_name] = round(cls_a["macro_f1"] * 100.0, 2)
            adv_f1s.append(cls_a["macro_f1"] * 100.0)
            adv_fprs.append(benign_a["benign_fpr_adv"] * 100.0)

        avg_f1 = statistics.mean(adv_f1s)
        row["Avg OutSpec"] = round(avg_f1, 2)
        row["Avg Delta"] = round(clean_f1 * 100.0 - avg_f1, 2)
        row["Avg Benign FPR"] = round(statistics.mean(adv_fprs), 2)
        rows.append(row)
        preds_map[sys_name] = sys_preds

    significance: Dict[str, Any] = {}
    for ours in ("PhoBERT EvidRobust s42", "PhoBERT EvidRobust+RuleNorm s42"):
        if ours not in preds_map:
            continue
        for base in ("PhoBERT AdvTrain s42", "PhoBERT AdvTrain+RuleNorm s42", "PhoBERT Standard s42"):
            if base not in preds_map:
                continue
            pkey = f"{ours}__vs__{base}"
            pres: Dict[str, Any] = {}
            split_a_list, split_b_list = [], []
            for _, skey in OUTSPEC_SPLITS:
                pa = preds_map[base][skey]
                pb = preds_map[ours][skey]
                b = paired_bootstrap_f1(y_true_ref, pa, pb, n_resamples=bootstrap_resamples, seed=seed)
                pres[skey] = {"delta": b["diff_b_minus_a"], "p_value": b["bootstrap_p"], "ci_95": [b["ci95_low"], b["ci95_high"]]}
                split_a_list.append(pa)
                split_b_list.append(pb)
            # Cluster-level paired bootstrap over utterance IDs for pooled_outspec.
            # Note: results_paper_ready/outspec_obfuscation.json holds the EC2 4x6680 sample-level bootstrap snapshot (see Sec. 4.3).
            ball = paired_bootstrap_cluster_f1(y_true_ref, split_a_list, split_b_list, n_resamples=bootstrap_resamples, seed=seed)
            pres["pooled_outspec"] = {
                "delta": ball["diff_b_minus_a"],
                "p_value": ball["bootstrap_p"],
                "ci_95": [ball["ci95_low"], ball["ci95_high"]],
                "resampling": "utterance_cluster",
            }
            significance[pkey] = pres

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"n_eval": len(y_true_ref), "splits": [s for _, s in OUTSPEC_SPLITS], "rows": rows, "significance": significance}
    (out_dir / "outspec_obfuscation.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    cols = ["system", "n_eval", "Clean", "Homoglyph", "Slash-Sep", "Sym-Leet", "Char-Perturb", "Avg OutSpec", "Avg Delta", "Avg Benign FPR"]
    with open(out_dir / "table_outspec_obfuscation.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    with open(out_dir / "table_outspec_obfuscation.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\small\n")
        f.write("\\begin{tabular}{lrrrrrrrr}\n\\toprule\n")
        f.write("System & Clean & Homogl. & Slash & Sym-Leet & Char-Pert. & Avg OutSpec & $\\Delta$ & Benign FPR \\\\\n\\midrule\n")
        for r in rows:
            f.write(
                f"{r['system']} & {r['Clean']:.2f} & {r['Homoglyph']:.2f} & {r['Slash-Sep']:.2f} & "
                f"{r['Sym-Leet']:.2f} & {r['Char-Perturb']:.2f} & {r['Avg OutSpec']:.2f} & "
                f"{r['Avg Delta']:.2f} & {r['Avg Benign FPR']:.2f} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\caption{Out-of-specification obfuscation evaluation on ViHSD test ($n=6,680$, zero overlap with \\texttt{RuleNorm} rules).}\n")
        f.write("\\end{table}\n")
    return payload


# ---------------------------------------------------------------------------
# 2) Post-hoc Gradient x Input ERASER Faithfulness for EvidRobust
# ---------------------------------------------------------------------------
def _compute_evidrobust_grad_x_input(
    model: EvidenceGroundedClassifier,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.enable_grad():
        embeds = model.encoder.get_input_embeddings()(input_ids).detach().requires_grad_(True)
        h = model.encoder(inputs_embeds=embeds, attention_mask=attention_mask).last_hidden_state
        head_dtype = model.rationale_head[0].weight.dtype
        if not torch.is_autocast_enabled("cuda") and h.dtype != head_dtype:
            h = h.to(head_dtype)
        evid_logits = model.rationale_head(h).squeeze(-1)
        evid_scores = torch.sigmoid(evid_logits) * attention_mask.float()
        weights = evid_scores / (evid_scores.sum(dim=-1, keepdim=True) + 1e-6)
        pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)
        logits = model.classifier(pooled)
        pred_cls = logits.argmax(dim=-1)
        selected = logits.gather(1, pred_cls.unsqueeze(1)).sum()
        grads = torch.autograd.grad(selected, embeds, retain_graph=False, create_graph=False)[0]
        raw = (grads * embeds).norm(dim=-1) * attention_mask.float()
        max_v = raw.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
        grad_scores = (raw / max_v) * attention_mask.float()
    return logits.detach(), grad_scores.detach(), evid_scores.detach()


def run_posthoc_eraser_eval(
    ckpt_dir: Path,
    clean_test_path: Path,
    adv_compound_path: Path,
    out_dir: Path,
    max_samples: int = 300,
    batch_size: int = 32,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, cfg = _load_checkpoint_model(ckpt_dir, device)
    assert isinstance(model, EvidenceGroundedClassifier)
    max_len = int(cfg.get("max_length", 256))
    word_agg = cfg.get("word_agg", "mean")
    collator = ViAdvCollator(pad_token_id=tokenizer.pad_token_id)

    def _eval_split(records: List[Dict[str, Any]], use_adv: bool) -> Dict[str, Any]:
        sub_recs = records[:max_samples]
        ds = ViAdvDataset(
            sub_recs, tokenizer=tokenizer, max_length=max_len, is_train=False,
            use_adv_view=False, use_precomputed_adv=use_adv,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
        preds, orig_probs, all_words, grad_wscores, intr_wscores = [], [], [], [], []
        for batch in loader:
            ids = batch["input_ids_adv" if use_adv else "input_ids_clean"].to(device)
            mask = batch["attention_mask_adv" if use_adv else "attention_mask_clean"].to(device)
            wids = batch["word_ids_adv" if use_adv else "word_ids_clean"].to(device)
            words_b = batch["adv_words" if use_adv else "clean_words"]
            logits, g_tok, i_tok = _compute_evidrobust_grad_x_input(model, ids, mask)
            probs = F.softmax(logits, dim=-1)
            pr = probs.argmax(dim=-1)
            mp = probs.gather(1, pr.unsqueeze(1)).squeeze(-1)
            preds.extend(pr.cpu().tolist())
            orig_probs.extend(mp.cpu().tolist())
            all_words.extend(words_b)

            gw, _ = pool_token_scores_to_words(g_tok, wids, batch["max_words"], agg=word_agg)
            iw, _ = pool_token_scores_to_words(i_tok, wids, batch["max_words"], agg=word_agg)
            for wl, gsl, isl in zip(words_b, gw.cpu().tolist(), iw.cpu().tolist()):
                grad_wscores.append(gsl[: len(wl)])
                intr_wscores.append(isl[: len(wl)])

        posthoc_m = evaluate_faithfulness(
            model, tokenizer, all_words, grad_wscores, preds, orig_probs, device, max_length=max_len, max_samples=max_samples
        )
        intrinsic_m = evaluate_faithfulness(
            model, tokenizer, all_words, intr_wscores, preds, orig_probs, device, max_length=max_len, max_samples=max_samples
        )
        return {"posthoc_grad_x_input": posthoc_m, "intrinsic_rationale_head": intrinsic_m}

    clean_res = _eval_split(load_jsonl(clean_test_path), use_adv=False)
    adv_res = _eval_split(load_jsonl(adv_compound_path), use_adv=True) if adv_compound_path.exists() else {}

    payload = {
        "checkpoint_dir": str(ckpt_dir.name),
        "max_samples": max_samples,
        "clean": clean_res,
        "compound_attack_s3": adv_res,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evidrobust_posthoc_eraser.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# 3) Gated RuleNorm Evaluation (pure per-sample combination of raw & RuleNorm)
# ---------------------------------------------------------------------------
GATE_POLICIES: Dict[str, Tuple[str, ...]] = {
    "gate_obf_or_nodiac": ("obfuscation_elongation", "no_diacritics"),
    "gate_obf_only": ("obfuscation_elongation",),
}


def apply_gated_predictions(
    texts: Sequence[str],
    raw_preds: Sequence[int],
    norm_preds: Sequence[int],
    trigger_categories: Tuple[str, ...],
) -> Tuple[List[int], int]:
    gated_preds: List[int] = []
    triggered = 0
    for txt, pr, pn in zip(texts, raw_preds, norm_preds):
        cats = detect_natural_noise_categories(txt)
        if any(c in cats for c in trigger_categories):
            gated_preds.append(int(pn))
            triggered += 1
        else:
            gated_preds.append(int(pr))
    return gated_preds, triggered


def _slice_f1_and_fpr(y_true: List[int], y_pred: List[int], indices: List[int], clean_preds_for_fpr: Optional[List[int]] = None) -> Dict[str, float]:
    yt = [y_true[i] for i in indices]
    yp = [y_pred[i] for i in indices]
    m = compute_classification_metrics(yt, yp)
    benign_total = sum(1 for y in yt if y == 0)
    b_fpr = (sum(1 for y, p in zip(yt, yp) if y == 0 and p != 0) / benign_total) * 100.0 if benign_total > 0 else 0.0
    out = {"macro_f1": m["macro_f1"] * 100.0, "class_2_f1": m.get("f1_class_2", 0.0) * 100.0, "benign_fpr": b_fpr}
    if clean_preds_for_fpr is not None:
        cp = [clean_preds_for_fpr[i] for i in indices]
        bm = compute_benign_adversarial_metrics(yt, cp, yp, clean_label=0)
        out["benign_fpr_adv"] = bm["benign_fpr_adv"] * 100.0
    return out


def run_gated_rulenorm_eval(
    runs_dir: Path,
    clean_test_path: Path,
    adv_dir: Path,
    out_dir: Path,
    bootstrap_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    clean_recs = load_jsonl(clean_test_path)
    y_true = [int(r["label"]) for r in clean_recs]
    clean_texts = [r["text"] for r in clean_recs]
    filt = filter_natural_noisy_records(clean_recs)
    noisy_idx = filt["noisy_indices"]
    std_clean_idx = filt["clean_indices"]
    all_idx = list(range(len(clean_recs)))

    s3_keys = [
        "diacritic_drop_s3",
        "diacritic_swap_s3",
        "teencode_phonetic_s3",
        "obfuscation_leetspeak_s3",
        "compound_attack_s3",
    ]
    adv_texts_by_split: Dict[str, List[str]] = {}
    for sk in s3_keys:
        ap = adv_dir / f"vihsd_test_{sk}.jsonl"
        if ap.exists():
            adv_texts_by_split[sk] = [r.get("adv_text", r["text"]) for r in load_jsonl(ap)]

    groups = [
        ("PhoBERT EvidRobust", ["phobert_evidence_robust_s42", "phobert_evidence_robust_s123", "phobert_evidence_robust_s2026"]),
        ("PhoBERT AdvTrain", ["phobert_adv_train_s42", "phobert_adv_train_s123", "phobert_adv_train_s2026"]),
        ("XLM-R EvidRobust (s42)", ["xlmr_evidence_robust_s42"]),
        ("ViSoBERT EvidRobust (s42)", ["visobert_evidence_robust_s42"]),
    ]

    summary_rows: List[Dict[str, Any]] = []
    significance: Dict[str, Any] = {}

    for grp_name, run_names in groups:
        variant_metrics: Dict[str, List[Dict[str, float]]] = {
            "Raw": [],
            "Uncond RuleNorm": [],
            "Gated (Obf+NoDiac)": [],
            "Gated (Obf-Only)": [],
        }
        s42_preds_clean: Dict[str, List[int]] = {}
        s42_preds_s3: Dict[str, Dict[str, List[int]]] = {}

        for r_idx, rn in enumerate(run_names):
            rpath = runs_dir / "vihsd" / rn
            raw_p = rpath / "eval_results_predictions.json"
            norm_p = rpath / "eval_results_rulenorm_predictions.json"
            if not raw_p.exists() or not norm_p.exists():
                continue
            raw_d = json.loads(raw_p.read_text(encoding="utf-8"))
            norm_d = json.loads(norm_p.read_text(encoding="utf-8"))

            yp_c_raw = raw_d["clean"]["y_pred"]
            yp_c_norm = norm_d["clean"]["y_pred"]
            yp_c_gateA, trigA_c = apply_gated_predictions(clean_texts, yp_c_raw, yp_c_norm, GATE_POLICIES["gate_obf_or_nodiac"])
            yp_c_gateB, trigB_c = apply_gated_predictions(clean_texts, yp_c_raw, yp_c_norm, GATE_POLICIES["gate_obf_only"])

            variants = {
                "Raw": (yp_c_raw, 0),
                "Uncond RuleNorm": (yp_c_norm, len(clean_texts)),
                "Gated (Obf+NoDiac)": (yp_c_gateA, trigA_c),
                "Gated (Obf-Only)": (yp_c_gateB, trigB_c),
            }
            if r_idx == 0:
                s42_preds_clean = {k: v[0] for k, v in variants.items()}

            for vname, (yp_c, trig_c) in variants.items():
                m_all = _slice_f1_and_fpr(y_true, yp_c, all_idx)
                m_noisy = _slice_f1_and_fpr(y_true, yp_c, noisy_idx)
                m_std = _slice_f1_and_fpr(y_true, yp_c, std_clean_idx)

                s3_f1s = []
                s3_trigs = []
                for sk in s3_keys:
                    if sk not in raw_d or sk not in norm_d or sk not in adv_texts_by_split:
                        continue
                    pr_a = raw_d[sk]["y_pred"]
                    pn_a = norm_d[sk]["y_pred"]
                    if vname == "Raw":
                        pa, trig_a = pr_a, 0
                    elif vname == "Uncond RuleNorm":
                        pa, trig_a = pn_a, len(adv_texts_by_split[sk])
                    elif vname == "Gated (Obf+NoDiac)":
                        pa, trig_a = apply_gated_predictions(adv_texts_by_split[sk], pr_a, pn_a, GATE_POLICIES["gate_obf_or_nodiac"])
                    else:
                        pa, trig_a = apply_gated_predictions(adv_texts_by_split[sk], pr_a, pn_a, GATE_POLICIES["gate_obf_only"])
                    if r_idx == 0:
                        s42_preds_s3.setdefault(vname, {})[sk] = pa
                    s3_f1s.append(compute_classification_metrics(y_true, pa)["macro_f1"] * 100.0)
                    s3_trigs.append((trig_a / max(len(adv_texts_by_split[sk]), 1)) * 100.0)

                variant_metrics[vname].append({
                    "clean_f1": m_all["macro_f1"],
                    "nat_noisy_f1": m_noisy["macro_f1"],
                    "std_clean_f1": m_std["macro_f1"],
                    "nat_noisy_fpr": m_noisy["benign_fpr"],
                    "avg_s3_f1": statistics.mean(s3_f1s) if s3_f1s else 0.0,
                    "trigger_pct_clean": (trig_c / len(clean_texts)) * 100.0,
                    "trigger_pct_s3": statistics.mean(s3_trigs) if s3_trigs else 0.0,
                })

        for vname, mlist in variant_metrics.items():
            if not mlist:
                continue
            def _fmt(key: str) -> str:
                vals = [x[key] for x in mlist]
                if len(vals) == 1:
                    return f"{vals[0]:.2f}"
                return f"{statistics.mean(vals):.2f} $\\pm$ {statistics.stdev(vals):.2f}"

            summary_rows.append({
                "system": grp_name,
                "policy": vname,
                "seeds": len(mlist),
                "trigger_pct": round(statistics.mean([x["trigger_pct_clean"] for x in mlist]), 1),
                "s3_trigger_pct": round(statistics.mean([x["trigger_pct_s3"] for x in mlist]), 1),
                "clean_f1": _fmt("clean_f1"),
                "nat_noisy_f1": _fmt("nat_noisy_f1"),
                "nat_noisy_fpr": _fmt("nat_noisy_fpr"),
                "std_clean_f1": _fmt("std_clean_f1"),
                "avg_s3_f1": _fmt("avg_s3_f1"),
            })

        if "Raw" in s42_preds_clean and "Gated (Obf+NoDiac)" in s42_preds_clean:
            for gname in ("Gated (Obf+NoDiac)", "Gated (Obf-Only)"):
                for base in ("Raw", "Uncond RuleNorm"):
                    b_nat = paired_bootstrap_f1(
                        [y_true[i] for i in noisy_idx],
                        [s42_preds_clean[base][i] for i in noisy_idx],
                        [s42_preds_clean[gname][i] for i in noisy_idx],
                        n_resamples=bootstrap_resamples,
                        seed=seed,
                    )
                    significance[f"{grp_name}::{gname}__vs__{base}::nat_noisy"] = {
                        "delta": b_nat["diff_b_minus_a"],
                        "p_value": b_nat["bootstrap_p"],
                        "ci_95": [b_nat["ci95_low"], b_nat["ci95_high"]],
                    }

    # CPU gate timing & per-attack S3 trigger breakdown
    normalizer = ClassicalVietnameseNormalizer()
    def _time_gate(texts: Sequence[str], trigger_cats: Optional[Tuple[str, ...]]) -> float:
        if not texts:
            return 0.0
        for _ in range(1):
            for t in texts:
                if trigger_cats is None:
                    normalizer.normalize(t)
                else:
                    cats = detect_natural_noise_categories(t)
                    if any(c in cats for c in trigger_cats):
                        normalizer.normalize(t)
        t0 = time.perf_counter()
        n_rep = 3
        for _ in range(n_rep):
            for t in texts:
                if trigger_cats is None:
                    normalizer.normalize(t)
                else:
                    cats = detect_natural_noise_categories(t)
                    if any(c in cats for c in trigger_cats):
                        normalizer.normalize(t)
        elapsed = time.perf_counter() - t0
        return round((elapsed / max(len(texts) * n_rep, 1)) * 1000.0, 4)

    s3_all_texts = [t for sk in s3_keys if sk in adv_texts_by_split for t in adv_texts_by_split[sk]]
    s3_trigger_by_split: Dict[str, Dict[str, float]] = {}
    for pol_name, cats in GATE_POLICIES.items():
        s3_trigger_by_split[pol_name] = {}
        for sk in s3_keys:
            if sk in adv_texts_by_split:
                txts = adv_texts_by_split[sk]
                trigs = sum(1 for t in txts if any(c in detect_natural_noise_categories(t) for c in cats))
                s3_trigger_by_split[pol_name][sk] = round((trigs / max(len(txts), 1)) * 100.0, 1)

    gate_latency_ms = {
        "Uncond RuleNorm": {"clean_ms": _time_gate(clean_texts, None), "s3_ms": _time_gate(s3_all_texts, None)},
        "Gated (Obf+NoDiac)": {"clean_ms": _time_gate(clean_texts, GATE_POLICIES["gate_obf_or_nodiac"]), "s3_ms": _time_gate(s3_all_texts, GATE_POLICIES["gate_obf_or_nodiac"])},
        "Gated (Obf-Only)": {"clean_ms": _time_gate(clean_texts, GATE_POLICIES["gate_obf_only"]), "s3_ms": _time_gate(s3_all_texts, GATE_POLICIES["gate_obf_only"])},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "rows": summary_rows,
        "significance_s42": significance,
        "stats": filt["stats"],
        "s3_trigger_by_split": s3_trigger_by_split,
        "gate_cpu_latency_ms_local": gate_latency_ms,
    }
    (out_dir / "gated_rulenorm_eval.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    cols = ["system", "policy", "seeds", "trigger_pct", "s3_trigger_pct", "clean_f1", "nat_noisy_f1", "nat_noisy_fpr", "std_clean_f1", "avg_s3_f1"]
    with open(out_dir / "table_gated_rulenorm.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: str(r[k]).replace(" $\\pm$ ", " ± ") for k in cols})

    with open(out_dir / "table_gated_rulenorm.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[t]\n\\centering\n\\small\n")
        f.write("\\begin{tabular}{llrrrrrrrr}\n\\toprule\n")
        f.write("System & Norm. Policy & Seeds & Clean Trig. & S3 Trig. & Clean & Nat. Noisy & Nat. FPR & Std. Clean & Avg S3 \\\\\n\\midrule\n")
        for r in summary_rows:
            f.write(
                f"{r['system']} & {r['policy']} & {r['seeds']} & {r['trigger_pct']:.1f} & {r['s3_trigger_pct']:.1f} & "
                f"{r['clean_f1']} & {r['nat_noisy_f1']} & {r['nat_noisy_fpr']} & "
                f"{r['std_clean_f1']} & {r['avg_s3_f1']} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\caption{Gated vs. unconditional \\texttt{RuleNorm} across Natural Noisy ($n=1,359$) and synthetic S3 splits.}\n")
        f.write("\\end{table*}\n")
    return payload


# ---------------------------------------------------------------------------
# 4) Qualitative Token-Level Rationale Extraction
# ---------------------------------------------------------------------------
def run_qualitative_rationales(
    runs_dir: Path,
    clean_test_path: Path,
    adv_dir: Path,
    out_dir: Path,
    max_candidates: int = 400,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev_model, ev_tok, ev_cfg = _load_checkpoint_model(runs_dir / "vihsd" / "phobert_evidence_robust_s42", device)
    st_model, st_tok, st_cfg = _load_checkpoint_model(runs_dir / "vihsd" / "phobert_standard_s42", device)
    assert isinstance(ev_model, EvidenceGroundedClassifier)
    assert isinstance(st_model, StandardEncoderClassifier)

    clean_recs = load_jsonl(clean_test_path)[:max_candidates]
    adv_splits = {}
    for sk in ("diacritic_swap_s3", "obfuscation_leetspeak_s3", "compound_attack_s3"):
        ap = adv_dir / f"vihsd_test_{sk}.jsonl"
        if ap.exists():
            adv_splits[sk] = load_jsonl(ap)[:max_candidates]

    def _infer_scores(model: torch.nn.Module, tok: Any, cfg: Dict[str, Any], recs: List[Dict[str, Any]], use_adv: bool) -> Tuple[List[int], List[List[str]], List[List[float]]]:
        ds = ViAdvDataset(recs, tokenizer=tok, max_length=int(cfg.get("max_length", 256)), is_train=False, use_adv_view=False, use_precomputed_adv=use_adv)
        loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=ViAdvCollator(pad_token_id=tok.pad_token_id))
        _, yp, _, words_l, wscores_l = _predict_with_word_scores(model, loader, device, use_adv_input=use_adv, need_word_scores=True, word_agg=cfg.get("word_agg", "mean"))
        return yp, words_l, wscores_l

    ev_c_p, ev_c_w, ev_c_s = _infer_scores(ev_model, ev_tok, ev_cfg, clean_recs, False)
    st_c_p, st_c_w, st_c_s = _infer_scores(st_model, st_tok, st_cfg, clean_recs, False)

    adv_outs: Dict[str, Dict[str, Any]] = {}
    for sk, recs in adv_splits.items():
        adv_outs[sk] = {
            "recs": recs,
            "ev": _infer_scores(ev_model, ev_tok, ev_cfg, recs, True),
            "st": _infer_scores(st_model, st_tok, st_cfg, recs, True),
        }

    # Select up to 5 illustrative examples: label in {1, 2} where EvidRobust is right cleanly AND under obfuscation/compound while Standard flips wrong, plus 1 benign label=0 example
    selected_examples: List[Dict[str, Any]] = []
    chosen_indices: set = set()

    for idx, rec in enumerate(clean_recs):
        lbl = int(rec["label"])
        wc = len(rec["text"].split())
        if wc < 5 or wc > 24 or lbl == 0:
            continue
        if ev_c_p[idx] != lbl:
            continue
        hits = []
        for sk, ao in adv_outs.items():
            if ao["ev"][0][idx] == lbl and ao["st"][0][idx] != lbl:
                hits.append(sk)
        if hits:
            chosen_indices.add(idx)
            entry = {
                "sample_index": idx,
                "id": rec.get("id", str(idx)),
                "gold_label": lbl,
                "clean_text": rec["text"],
                "ev_clean_pred": ev_c_p[idx],
                "st_clean_pred": st_c_p[idx],
                "ev_clean_top_words": sorted(zip(ev_c_w[idx], [round(x, 3) for x in ev_c_s[idx]]), key=lambda t: t[1], reverse=True)[:5],
                "st_clean_top_words": sorted(zip(st_c_w[idx], [round(x, 3) for x in st_c_s[idx]]), key=lambda t: t[1], reverse=True)[:5],
                "attacks": {},
            }
            for sk, ao in adv_outs.items():
                ep, ew, es = ao["ev"]
                sp, sw, ss = ao["st"]
                entry["attacks"][sk] = {
                    "adv_text": ao["recs"][idx].get("adv_text", ao["recs"][idx]["text"]),
                    "ev_pred": ep[idx],
                    "st_pred": sp[idx],
                    "ev_top_words": sorted(zip(ew[idx], [round(x, 3) for x in es[idx]]), key=lambda t: t[1], reverse=True)[:5],
                    "st_top_words": sorted(zip(sw[idx], [round(x, 3) for x in ss[idx]]), key=lambda t: t[1], reverse=True)[:5],
                }
            selected_examples.append(entry)
            if len(selected_examples) >= 4:
                break

    # Add 1 benign (label=0) example where Standard false-positives on attack while EvidRobust stays benign
    for idx, rec in enumerate(clean_recs):
        if int(rec["label"]) != 0 or idx in chosen_indices:
            continue
        wc = len(rec["text"].split())
        if wc < 5 or wc > 24 or ev_c_p[idx] != 0:
            continue
        if any(ao["ev"][0][idx] == 0 and ao["st"][0][idx] != 0 for ao in adv_outs.values()):
            entry = {
                "sample_index": idx,
                "id": rec.get("id", str(idx)),
                "gold_label": 0,
                "clean_text": rec["text"],
                "ev_clean_pred": ev_c_p[idx],
                "st_clean_pred": st_c_p[idx],
                "ev_clean_top_words": sorted(zip(ev_c_w[idx], [round(x, 3) for x in ev_c_s[idx]]), key=lambda t: t[1], reverse=True)[:5],
                "st_clean_top_words": sorted(zip(st_c_w[idx], [round(x, 3) for x in st_c_s[idx]]), key=lambda t: t[1], reverse=True)[:5],
                "attacks": {},
            }
            for sk, ao in adv_outs.items():
                ep, ew, es = ao["ev"]
                sp, sw, ss = ao["st"]
                entry["attacks"][sk] = {
                    "adv_text": ao["recs"][idx].get("adv_text", ao["recs"][idx]["text"]),
                    "ev_pred": ep[idx],
                    "st_pred": sp[idx],
                    "ev_top_words": sorted(zip(ew[idx], [round(x, 3) for x in es[idx]]), key=lambda t: t[1], reverse=True)[:5],
                    "st_top_words": sorted(zip(sw[idx], [round(x, 3) for x in ss[idx]]), key=lambda t: t[1], reverse=True)[:5],
                }
            selected_examples.append(entry)
            break

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"num_examples": len(selected_examples), "examples": selected_examples}
    (out_dir / "qualitative_rationale_examples.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = ["# Qualitative Rationale Examples (ViHSD s42)\n"]
    for i, ex in enumerate(selected_examples, 1):
        md_lines.append(f"## Example {i} (id={ex['id']}, gold={ex['gold_label']})")
        md_lines.append(f"- **Clean:** `{ex['clean_text']}`")
        md_lines.append(f"- **EvidRobust clean top words (pred={ex['ev_clean_pred']}):** {ex['ev_clean_top_words']}")
        md_lines.append(f"- **Standard clean top words (pred={ex['st_clean_pred']}):** {ex['st_clean_top_words']}")
        for sk, ak in ex["attacks"].items():
            md_lines.append(f"  - **{sk}:** `{ak['adv_text']}` | EvidRobust pred={ak['ev_pred']} {ak['ev_top_words']} | Standard pred={ak['st_pred']} {ak['st_top_words']}")
        md_lines.append("")
    (out_dir / "qualitative_rationale_examples.md").write_text("\n".join(md_lines), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# 5) Seed-2026 min_checkpoint_epoch=2 Comparison
# ---------------------------------------------------------------------------
def _avg_s3_f1_pct(eval_d: Dict[str, Any]) -> float:
    vals = [v["macro_f1"] * 100.0 for k, v in eval_d.get("adversarial", {}).items() if k.endswith("_s3")]
    return statistics.mean(vals) if vals else 0.0


def run_seed2026_minep2_compare(runs_dir: Path, out_dir: Path) -> Dict[str, Any]:
    vihsd = runs_dir / "vihsd"
    ep1_dir = vihsd / "phobert_evidence_robust_s2026"
    ep2_dir = vihsd / "phobert_evidence_robust_s2026_minep2"
    if not (ep2_dir / "eval_results.json").exists():
        return {"status": "missing_minep2_run"}

    def _summarize_run(rdir: Path, eval_fname: str) -> Dict[str, Any]:
        ed = json.loads((rdir / eval_fname).read_text(encoding="utf-8"))
        return {
            "clean_f1": round(ed["clean"]["macro_f1"] * 100.0, 2),
            "avg_s3_f1": round(_avg_s3_f1_pct(ed), 2),
            "compound_s3_f1": round(ed["adversarial"].get("compound_attack_s3", {}).get("macro_f1", 0.0) * 100.0, 2),
        }

    ep2_hist = json.loads((ep2_dir / "train_history.json").read_text(encoding="utf-8")) if (ep2_dir / "train_history.json").exists() else []
    selected_ep2 = None
    best_s = -1.0
    for ep in ep2_hist:
        if ep.get("epoch", 0) >= 2 and ep.get("selection_score", -1.0) > best_s:
            best_s = ep["selection_score"]
            selected_ep2 = ep["epoch"]

    # Compute 3-seed mean +/- std with s42, s123, s2026_minep2
    ms_raw = [_summarize_run(vihsd / rn, "eval_results.json") for rn in ("phobert_evidence_robust_s42", "phobert_evidence_robust_s123", "phobert_evidence_robust_s2026_minep2") if (vihsd / rn / "eval_results.json").exists()]
    ms_rn = [_summarize_run(vihsd / rn, "eval_results_rulenorm.json") for rn in ("phobert_evidence_robust_s42", "phobert_evidence_robust_s123", "phobert_evidence_robust_s2026_minep2") if (vihsd / rn / "eval_results_rulenorm.json").exists()]

    def _agg(items: List[Dict[str, Any]]) -> Dict[str, str]:
        if not items:
            return {}
        return {
            k: f"{statistics.mean([x[k] for x in items]):.2f} ± {statistics.stdev([x[k] for x in items]):.2f}" if len(items) > 1 else f"{items[0][k]:.2f}"
            for k in ("clean_f1", "avg_s3_f1", "compound_s3_f1")
        }

    payload = {
        "original_s2026_raw": _summarize_run(ep1_dir, "eval_results.json") if (ep1_dir / "eval_results.json").exists() else None,
        "original_s2026_rulenorm": _summarize_run(ep1_dir, "eval_results_rulenorm.json") if (ep1_dir / "eval_results_rulenorm.json").exists() else None,
        "minep2_s2026_selected_epoch": selected_ep2,
        "minep2_s2026_raw": _summarize_run(ep2_dir, "eval_results.json"),
        "minep2_s2026_rulenorm": _summarize_run(ep2_dir, "eval_results_rulenorm.json") if (ep2_dir / "eval_results_rulenorm.json").exists() else None,
        "multiseed_3s_with_minep2_raw": _agg(ms_raw),
        "multiseed_3s_with_minep2_rulenorm": _agg(ms_rn),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "seed2026_minep2_comparison.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Package B additional evaluations.")
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--clean_test", type=str, default="data/raw/vihsd_test.jsonl")
    parser.add_argument("--adv_dir", type=str, default="data/adv")
    parser.add_argument("--outspec_dir", type=str, default="data/adv_unseen_obf")
    parser.add_argument("--out_dir", type=str, default="results_paper_ready")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--bootstrap_resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_all", action="store_true")
    parser.add_argument("--run_outspec", action="store_true")
    parser.add_argument("--run_posthoc_eraser", action="store_true")
    parser.add_argument("--run_gated_rulenorm", action="store_true")
    parser.add_argument("--run_qualitative", action="store_true")
    parser.add_argument("--run_seed2026_compare", action="store_true")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    clean_test = Path(args.clean_test)
    adv_dir = Path(args.adv_dir)
    out_dir = Path(args.out_dir)

    if args.run_all or args.run_outspec:
        print(">>> [Package B Extra 1] Out-of-Spec Obfuscation Benchmark")
        run_outspec_benchmark(runs_dir, clean_test, Path(args.outspec_dir), out_dir, batch_size=args.batch_size, bootstrap_resamples=args.bootstrap_resamples, seed=args.seed)

    if args.run_all or args.run_posthoc_eraser:
        print(">>> [Package B Extra 2] Post-hoc Gradient x Input ERASER on EvidRobust s42")
        run_posthoc_eraser_eval(
            runs_dir / "vihsd" / "phobert_evidence_robust_s42",
            clean_test,
            adv_dir / "vihsd_test_compound_attack_s3.jsonl",
            out_dir,
            max_samples=300,
            batch_size=32,
        )

    if args.run_all or args.run_gated_rulenorm:
        print(">>> [Package B Extra 3] Gated RuleNorm on Natural Noisy Subset & Synthetic S3")
        run_gated_rulenorm_eval(runs_dir, clean_test, adv_dir, out_dir, bootstrap_resamples=args.bootstrap_resamples, seed=args.seed)

    if args.run_all or args.run_qualitative:
        print(">>> [Package B Extra 4] Qualitative Token-Level Rationale Extraction")
        run_qualitative_rationales(runs_dir, clean_test, adv_dir, out_dir)

    if args.run_all or args.run_seed2026_compare:
        print(">>> [Package B Extra 5] Seed-2026 min_checkpoint_epoch=2 Comparison")
        run_seed2026_minep2_compare(runs_dir, out_dir)

    print("Package B extra evaluations finished ->", out_dir)


if __name__ == "__main__":
    main()
