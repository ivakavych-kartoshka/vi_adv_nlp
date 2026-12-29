"""Aggregate One-At-a-Time (OAT) Hyperparameter Sensitivity Results for EvidRobust.

Reads train_history.json, eval_results.json, and (optional) eval_results_rulenorm.json
for alpha in {0.0, 0.3, 0.5, 0.7}, beta in {0.0, 0.1, 0.3, 0.5}, and gamma in {0.0, 0.01, 0.05, 0.1}.
Reports BOTH validation selection metrics (Dev Clean, Dev Adv Compound-S2, Selection Score)
used to justify hyperparameter selection AND test robustness/faithfulness metrics.

Outputs:
  - hparam_sensitivity.json
  - table_hparam_sensitivity.csv
  - table_hparam_sensitivity.tex  (Springer LNCS booktabs-ready)
  - fig_hparam_sensitivity.pdf    (3-panel publication vector plot)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

S3_KEYS = (
    "diacritic_drop_s3",
    "diacritic_swap_s3",
    "teencode_phonetic_s3",
    "obfuscation_leetspeak_s3",
    "compound_attack_s3",
)

# (group_key, param_latex, value_str, value_float, run_dirname, is_default)
SPECS: List[Tuple[str, str, str, float, str, bool]] = [
    # Alpha sweep (beta=0.3, gamma=0.05)
    ("alpha", r"$\alpha$", "0.0", 0.0, "ablation_wo_cons_s42", False),
    ("alpha", r"$\alpha$", "0.3", 0.3, "hparam_alpha_0.3_s42", False),
    ("alpha", r"$\alpha$", "0.5", 0.5, "phobert_evidence_robust_s42", True),
    ("alpha", r"$\alpha$", "0.7", 0.7, "hparam_alpha_0.7_s42", False),
    # Beta sweep (alpha=0.5, gamma=0.05)
    ("beta", r"$\beta$", "0.0", 0.0, "ablation_wo_evid_s42", False),
    ("beta", r"$\beta$", "0.1", 0.1, "hparam_beta_0.1_s42", False),
    ("beta", r"$\beta$", "0.3", 0.3, "phobert_evidence_robust_s42", True),
    ("beta", r"$\beta$", "0.5", 0.5, "hparam_beta_0.5_s42", False),
    # Gamma sweep (alpha=0.5, beta=0.3)
    ("gamma", r"$\gamma$", "0.00", 0.0, "ablation_wo_sparse_s42", False),
    ("gamma", r"$\gamma$", "0.01", 0.01, "hparam_gamma_0.01_s42", False),
    ("gamma", r"$\gamma$", "0.05", 0.05, "phobert_evidence_robust_s42", True),
    ("gamma", r"$\gamma$", "0.10", 0.1, "hparam_gamma_0.1_s42", False),
]


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_run_metrics(run_dir: Path) -> Optional[Dict[str, Any]]:
    hist_path = run_dir / "train_history.json"
    eval_path = run_dir / "eval_results.json"
    if not hist_path.exists() or not eval_path.exists():
        return None

    hist = _load_json(hist_path)
    ev = _load_json(eval_path)

    best_ep = max(hist, key=lambda ep: float(ep.get("selection_score", -1.0)))
    dev_clean = float(best_ep["dev_clean"]["macro_f1"]) * 100.0
    dev_adv_obj = best_ep.get("dev_adv_compound_s2") or {}
    dev_adv = float(dev_adv_obj.get("macro_f1", 0.0)) * 100.0
    sel_score = float(best_ep["selection_score"]) * 100.0

    adv = ev["adversarial"]
    test_clean = float(ev["clean"]["macro_f1"]) * 100.0
    test_avg_s3 = sum(float(adv[k]["macro_f1"]) for k in S3_KEYS) / len(S3_KEYS) * 100.0
    test_comp_s3 = float(adv["compound_attack_s3"]["macro_f1"]) * 100.0
    test_fpr = (
        sum(float(adv[k]["benign_adversarial"]["benign_fpr_adv"]) for k in S3_KEYS)
        / len(S3_KEYS)
        * 100.0
    )

    clean_faith = ev["clean"].get("faithfulness") or {}
    adv_faith = adv["compound_attack_s3"].get("faithfulness") or {}
    clean_comp = clean_faith.get("comprehensiveness")
    clean_suff = clean_faith.get("sufficiency")
    adv_comp = adv_faith.get("comprehensiveness")
    adv_suff = adv_faith.get("sufficiency")

    rn_avg_s3: Optional[float] = None
    rn_comp_s3: Optional[float] = None
    rn_path = run_dir / "eval_results_rulenorm.json"
    if rn_path.exists():
        ev_rn = _load_json(rn_path)
        adv_rn = ev_rn["adversarial"]
        rn_avg_s3 = sum(float(adv_rn[k]["macro_f1"]) for k in S3_KEYS) / len(S3_KEYS) * 100.0
        rn_comp_s3 = float(adv_rn["compound_attack_s3"]["macro_f1"]) * 100.0

    # Non-vacuous convergence check
    final_loss = float(hist[-1]["train_losses"]["loss"])
    min_cls_f1 = min(
        float(ev["clean"][f"f1_class_{c}"]) * 100.0 for c in (0, 1, 2) if f"f1_class_{c}" in ev["clean"]
    )

    return {
        "selected_epoch": int(best_ep["epoch"]),
        "final_train_loss": round(final_loss, 4),
        "min_class_clean_f1": round(min_cls_f1, 2),
        "dev_clean_f1": round(dev_clean, 2),
        "dev_adv_f1": round(dev_adv, 2),
        "dev_sel_score": round(sel_score, 2),
        "test_clean_f1": round(test_clean, 2),
        "test_avg_s3_f1": round(test_avg_s3, 2),
        "test_comp_s3_f1": round(test_comp_s3, 2),
        "test_benign_fpr": round(test_fpr, 2),
        "rulenorm_avg_s3_f1": round(rn_avg_s3, 2) if rn_avg_s3 is not None else None,
        "rulenorm_comp_s3_f1": round(rn_comp_s3, 2) if rn_comp_s3 is not None else None,
        "clean_comp": round(float(clean_comp), 4) if clean_comp is not None else None,
        "clean_suff": round(float(clean_suff), 4) if clean_suff is not None else None,
        "adv_comp": round(float(adv_comp), 4) if adv_comp is not None else None,
        "adv_suff": round(float(adv_suff), 4) if adv_suff is not None else None,
    }


def _fmt(val: Optional[float], dec: int = 2) -> str:
    if val is None:
        return "--"
    return f"{val:.{dec}f}"


def _write_latex_table(rows: List[Dict[str, Any]], out_tex: Path) -> None:
    # Determine best per group for bolding (dev_sel_score, test_avg_s3_f1, adv_suff)
    best_by_group: Dict[str, Dict[str, float]] = {}
    for g in ("alpha", "beta", "gamma"):
        grows = [r for r in rows if r["group"] == g and r["status"] == "ok"]
        if not grows:
            continue
        best_by_group[g] = {
            "dev_sel_score": max(r["dev_sel_score"] for r in grows),
            "test_avg_s3_f1": max(r["test_avg_s3_f1"] for r in grows),
            "adv_suff": min(r["adv_suff"] for r in grows if r["adv_suff"] is not None),
        }

    lines = [
        r"\begin{table}[tbp]",
        r"\centering",
        r"\footnotesize",
        r"\caption{One-at-a-time (OAT) hyperparameter sensitivity analysis of \method{} loss weights ($\alpha$, $\beta$, $\gamma$) on \vihsd{} (\phobert{}, seed~42). Selection is guided by the composite development score $\text{Dev Sel.}=\tfrac{1}{2}(\text{Dev Clean}+\text{Dev Adv Comp.-S2})$; test robustness and ERASER sufficiency ($n=300$) verify stability. Default configuration ($\alpha=0.5, \beta=0.3, \gamma=0.05$) is marked with $^\star$. Best values per sweep are in \textbf{bold}.}",
        r"\label{tab:hparam_sensitivity}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrr}",
        r"\toprule",
        r"Param. & Value & Dev Clean & Dev Adv & Dev Sel. & Test Clean & Avg S3 & Comp.\ S3 & +RN S3 & Benign FPR ($\downarrow$) & Adv Suff.\ ($\downarrow$) \\",
        r"\midrule",
    ]

    group_order = [
        ("alpha", r"$\alpha$ ($\beta{=}0.3, \gamma{=}0.05$)"),
        ("beta", r"$\beta$ ($\alpha{=}0.5, \gamma{=}0.05$)"),
        ("gamma", r"$\gamma$ ($\alpha{=}0.5, \beta{=}0.3$)"),
    ]

    for g_idx, (gkey, glabel) in enumerate(group_order):
        grows = [r for r in rows if r["group"] == gkey and r["status"] == "ok"]
        if not grows:
            continue
        if g_idx > 0:
            lines.append(r"\midrule")
        b = best_by_group[gkey]
        for i, r in enumerate(grows):
            p_cell = f"\\multirow{{{len(grows)}}}{{*}}{{{glabel}}}" if i == 0 else ""
            v_cell = f"{r['value_str']}$^\\star$" if r["is_default"] else r["value_str"]

            def _maybe_bold(val: Optional[float], key: str, dec: int = 2) -> str:
                s = _fmt(val, dec)
                if val is not None and key in b and abs(val - b[key]) < 1e-9:
                    return f"\\textbf{{{s}}}"
                return s

            lines.append(
                f"{p_cell} & {v_cell} & {_fmt(r['dev_clean_f1'])} & {_fmt(r['dev_adv_f1'])} & "
                f"{_maybe_bold(r['dev_sel_score'], 'dev_sel_score')} & {_fmt(r['test_clean_f1'])} & "
                f"{_maybe_bold(r['test_avg_s3_f1'], 'test_avg_s3_f1')} & {_fmt(r['test_comp_s3_f1'])} & "
                f"{_fmt(r['rulenorm_avg_s3_f1'])} & {_fmt(r['test_benign_fpr'])} & "
                f"{_maybe_bold(r['adv_suff'], 'adv_suff', 4)} \\\\"
            )

    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_sensitivity(rows: List[Dict[str, Any]], out_pdf: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 2.85))
    panels = [
        ("alpha", r"(a) Consistency Weight $\alpha$", 0.5),
        ("beta", r"(b) Evidence Weight $\beta$", 0.3),
        ("gamma", r"(c) Sparsity Weight $\gamma$", 0.05),
    ]

    for idx, (gkey, title, default_v) in enumerate(panels):
        ax = axes[idx]
        grows = [r for r in rows if r["group"] == gkey and r["status"] == "ok"]
        if not grows:
            ax.set_title(title + " (no data)")
            continue
        xs = list(range(len(grows)))
        xlabels = [r["value_str"] + ("*" if r["is_default"] else "") for r in grows]
        dev_sel = [r["dev_sel_score"] for r in grows]
        test_s3 = [r["test_avg_s3_f1"] for r in grows]
        adv_suff = [r["adv_suff"] for r in grows]

        l1, = ax.plot(xs, dev_sel, marker="o", linewidth=1.6, color="#1D4ED8", label="Dev Selection Score (%)")
        l2, = ax.plot(xs, test_s3, marker="s", linewidth=1.6, linestyle="--", color="#0F766E", label="Test Avg S3 F1 (%)")
        for i_pt, (x, y) in enumerate(zip(xs, test_s3)):
            if gkey == "gamma":
                offsets = {0: (0, -12), 1: (18, 7), 2: (0, 8), 3: (0, 8)}
                xy_off = offsets.get(i_pt, (0, -12))
            else:
                xy_off = (0, -12)
            ax.annotate(f"{y:.1f}", (x, y), xytext=xy_off, textcoords="offset points",
                        ha="center", fontsize=6.8, color="#0F766E")
        for x, y in zip(xs, dev_sel):
            ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=6.8, color="#1D4ED8")

        def_idx = next((i for i, r in enumerate(grows) if r["is_default"]), None)
        if def_idx is not None:
            ax.axvline(def_idx, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=0)

        ax.set_title(title, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels)
        ax.set_xlim(-0.42, len(xs) - 1 + 0.42)
        ax.set_ylim(50.0, 66.5)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        if idx == 0:
            ax.set_ylabel("Macro-F1 / Dev Score (%)")

        # Secondary axis on gamma panel to show ERASER Adv Sufficiency (lower is better)
        if gkey == "gamma" and all(v is not None for v in adv_suff):
            ax2 = ax.twinx()
            ax2.spines["top"].set_visible(False)
            l3, = ax2.plot(xs, adv_suff, marker="^", linewidth=1.4, linestyle="-.", color="#B91C1C", label="Adv Sufficiency (↓)")
            suff_offsets = {0: (16, 2), 1: (-17, -11), 2: (0, -13), 3: (0, -13)}
            for i_pt, (x, y) in enumerate(zip(xs, adv_suff)):
                ax2.annotate(f"{y:.3f}", (x, y), xytext=suff_offsets.get(i_pt, (0, -13)),
                             textcoords="offset points", ha="center", fontsize=6.6, color="#B91C1C")
            ax2.set_ylabel("Adv Sufficiency (↓)", color="#B91C1C")
            ax2.tick_params(axis="y", colors="#B91C1C")
            ax2.set_ylim(0.045, 0.275)
        else:
            ax.spines["right"].set_visible(False)

    # Unified bottom legend
    handles = [
        plt.Line2D([0], [0], color="#1D4ED8", marker="o", lw=1.6, label="Dev Selection Score (%)"),
        plt.Line2D([0], [0], color="#0F766E", marker="s", lw=1.6, ls="--", label="Test Avg S3 F1 (%)"),
        plt.Line2D([0], [0], color="#B91C1C", marker="^", lw=1.4, ls="-.", label="Adv Sufficiency (↓, panel c)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    plt.tight_layout(rect=[0, 0.08, 1, 1], w_pad=1.0)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize OAT hyperparameter sensitivity runs.")
    parser.add_argument("--runs_dir", type=str, default="runs/vihsd")
    parser.add_argument("--out_dir", type=str, default="results_paper_ready")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for gkey, platex, vstr, vfloat, rname, is_def in SPECS:
        m = _extract_run_metrics(runs_dir / rname)
        row: Dict[str, Any] = {
            "group": gkey,
            "param": platex,
            "value_str": vstr,
            "value": vfloat,
            "run": rname,
            "is_default": is_def,
            "status": "ok" if m is not None else "missing",
        }
        if m is not None:
            row.update(m)
        rows.append(row)

    # Save JSON
    out_json = out_dir / "hparam_sensitivity.json"
    out_json.write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save CSV
    csv_cols = [
        "group", "value_str", "is_default", "run", "status", "selected_epoch",
        "final_train_loss", "min_class_clean_f1",
        "dev_clean_f1", "dev_adv_f1", "dev_sel_score",
        "test_clean_f1", "test_avg_s3_f1", "test_comp_s3_f1",
        "rulenorm_avg_s3_f1", "rulenorm_comp_s3_f1", "test_benign_fpr",
        "clean_comp", "clean_suff", "adv_comp", "adv_suff",
    ]
    out_csv = out_dir / "table_hparam_sensitivity.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Save LaTeX table and vector figure
    _write_latex_table(rows, out_dir / "table_hparam_sensitivity.tex")
    _plot_sensitivity(rows, out_dir / "fig_hparam_sensitivity.pdf")

    ok_cnt = sum(1 for r in rows if r["status"] == "ok")
    print(f"Summarized {ok_cnt}/{len(rows)} sensitivity rows -> {out_dir}")
    for r in rows:
        if r["status"] == "ok":
            star = "*" if r["is_default"] else " "
            print(
                f"  {r['group']:5s}={r['value_str']:4s}{star} | Ep={r['selected_epoch']} | "
                f"DevSel={r['dev_sel_score']:5.2f} (Clean={r['dev_clean_f1']:5.2f}, Adv={r['dev_adv_f1']:5.2f}) | "
                f"TestAvgS3={r['test_avg_s3_f1']:5.2f} | +RN={_fmt(r['rulenorm_avg_s3_f1']):>5s} | "
                f"AdvSuff={_fmt(r['adv_suff'], 4)}"
            )
        else:
            print(f"  {r['group']:5s}={r['value_str']:4s}  | [MISSING: {r['run']}]")


if __name__ == "__main__":
    main()
