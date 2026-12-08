#!/usr/bin/env python3
"""Generate the Layer-1 public publication figures (300-DPI SVG + PDF + PNG)
for the `cellgemma-ipf-benchmark` repository.

SCOPE:
  - Includes ONLY Layer-1 public methodology & safety benchmarks:
      Fig 1: 4-state Habermann->Adams cross-cohort replication & 4x10 marker matrix.
      Fig 2: CellGemma-E4B greedy prefix truncation ablation (k=128..4096) & ECM decay.
      Fig 3: Pure-BF16 vLLM L4 prefix-cached serving speedup (15.1x) vs sequential HF.
      Fig 4: Habermann pulmonary ITGB6 distribution & 4th-state Healthy AT2 Safety Gate
             (public SoC controls + aggregate anonymized benchmark distribution only).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent


def figure(width: str = "double", aspect: float = 0.45, ncols: int = 1, gridspec_kw: dict | None = None):
    w_in = 7.2 if width == "double" else 3.5
    fig, axes = plt.subplots(1, ncols, figsize=(w_in, w_in * aspect), gridspec_kw=gridspec_kw)
    for ax in (axes if isinstance(axes, np.ndarray) else [axes]):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    return fig, axes

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
AMBER = "#E69F00"
SKY = "#56B4E9"
GREY = "#7A7A7A"
DARK = "#222222"


def add_panel_labels(axes, dx: float = -0.15, dy: float = 1.06) -> None:
    for i, ax in enumerate(axes):
        ax.text(dx, dy, f"({chr(ord('a') + i)})", transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", va="bottom", ha="left", color=DARK)


def save_300dpi(fig_obj, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig_obj.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig_obj.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig_obj.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig_obj)
    print(f"[safe-fig] saved {stem.name}.{{svg,pdf,png}} (300 DPI)")


def make_fig3a_safe() -> None:
    bench = json.loads((ROOT / "benchmarks/benchmarks_cellgemma.json").read_text(encoding="utf-8"))
    mb = json.loads((ROOT / "benchmarks/vllm_microbench_result.json").read_text(encoding="utf-8"))

    hf_s = bench["hardware_telemetry"]["paso_a_384_15mols"]["seconds_per_compound"]
    hf_tps = bench["hardware_telemetry"]["paso_a_384_15mols"]["tokens_per_second"]
    vllm_s = mb["selected_seconds_per_compound"]
    vllm_tps = mb["attempts"][0]["tokens_per_second"]
    speedup = hf_s / vllm_s

    fig, (ax1, ax2) = figure("double", aspect=0.42, ncols=2, gridspec_kw={"width_ratios": [1.0, 1.0]})

    engines = ["HF Transformers\n(SDPA seq.)", "vLLM L4 BF16\n(Prefix-cached)"]
    tps_vals = [hf_tps, vllm_tps]
    bars = ax1.bar(engines, tps_vals, width=0.42, color=[GREY, BLUE])
    for bar, tps, spc in zip(bars, tps_vals, [hf_s, vllm_s]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4.5,
                 f"{tps:.1f} tok/s\n({spc:.2f} s/comp)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.annotate(f"{speedup:.1f}$\\times$ speedup\nPure BF16 (24 GB L4)\n16.79 GB VRAM",
                 xy=(0.78, vllm_tps * 0.52), xytext=(-0.38, 92),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
                 fontsize=6.9, color=TEAL, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#EFFAF5", ec=TEAL, lw=0.85))
    ax1.set_xlim(-0.55, 1.48)
    ax1.set_ylim(0, 185)
    ax1.set_ylabel("Generation throughput (tokens / s)", fontsize=8.0)
    ax1.set_title("Prefix-cached vLLM throughput ($k=384$)", fontsize=8.3, pad=10)

    # Panel B: Latency comparison (log-friendly horizontal bar) + preserved calibration metrics
    metrics = ["Core ECM\nROC-AUC\n(n=15)", "4-Clinical\nDual AUC\n(n=14)", "Prefix Determinism\n(0-384 vs 4096)"]
    vals = [0.870, 0.800, 1.000]
    cols = [BLUE, TEAL, SKY]
    x = np.arange(len(metrics))
    b2 = ax2.bar(x, vals, width=0.48, color=cols)
    for bar, v in zip(b2, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}" if v < 1.0 else "1.000\n(exact)",
                 ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=DARK)
    ax2.axhline(0.52, color=VERMILION, linestyle="--", linewidth=1.1, label="Legacy pooled fib. AUC (0.52)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=7.3)
    ax2.set_ylim(0, 1.24)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("Benchmark fidelity / ROC-AUC", fontsize=8.0)
    ax2.set_title("Preserved calibration under vLLM BF16", fontsize=8.3, pad=10)
    ax2.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.95)

    add_panel_labels([ax1, ax2], dx=-0.14, dy=1.06)
    save_300dpi(fig, OUT_DIR / "fig3a_vllm_speedup_safe")


def make_fig4_safe() -> None:
    itgb6_lines = (ROOT / "research/adv_1107_itgb6_resultados.txt").read_text(encoding="utf-8").splitlines()
    ct_rows = []
    for ln in itgb6_lines[2:13]:
        parts = ln.split()
        if len(parts) >= 6:
            share_umi = float(parts[-1])
            share_pos = float(parts[-2])
            ct_name = " ".join(parts[:-5])
            ct_rows.append((ct_name, share_pos * 100.0, share_umi * 100.0))
    ct_rows.sort(key=lambda r: -r[2])
    top_ct = ct_rows[:6]

    df = pd.read_parquet(ROOT / "data/processed/tested_ledger.parquet")
    casc = df[df["at2_selectivity_index"].notna()].copy()
    path_cols = ["score_myofibroblast_cthrc1", "score_aberrant_basaloid_krt17", "score_macrophage_spp1"]
    casc["mean_path_rev"] = casc[path_cols].mean(axis=1, skipna=True)

    fig, (ax1, ax2) = figure("double", aspect=0.45, ncols=2, gridspec_kw={"width_ratios": [0.95, 1.15]})

    y = np.arange(len(top_ct))
    ct_names = [r[0] for r in top_ct]
    sh_pos = [r[1] for r in top_ct]
    sh_umi = [r[2] for r in top_ct]
    h = 0.36
    ax1.barh(y - h / 2, sh_pos, height=h, color=BLUE, label="% of 5,269 ITGB6+ cells")
    ax1.barh(y + h / 2, sh_umi, height=h, color=VERMILION, label="% of 14,545 ITGB6 UMI")
    for i, (sp_v, su_v) in enumerate(zip(sh_pos, sh_umi)):
        ax1.text(max(sp_v, su_v) + 1.3, i, f"{sp_v:.1f}% / {su_v:.1f}%", va="center", fontsize=6.7)
    ax1.set_yticks(y)
    ax1.set_yticklabels(ct_names, fontsize=7.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 92)
    ax1.set_xlabel("Share of pulmonary ITGB6 pool (%)", fontsize=8.0)
    ax1.set_title("Pulmonary ITGB6 distribution (Habermann)", fontsize=8.3, pad=10)
    ax1.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.95)

    non_ctrl = casc[~casc["is_control"]].copy()
    ctrls = casc[casc["is_control"]].copy()
    rng = np.random.default_rng(42)
    non_ctrl["at2_jitter"] = non_ctrl["at2_disruption"] + rng.uniform(-0.005, 0.005, size=len(non_ctrl))

    color_map = {
        "PASS_SELECTIVE": (TEAL, "PASS_SELECTIVE (44 anon. + 1 SoC)"),
        "PASS_WITH_CAUTION": (SKY, "PASS_WITH_CAUTION (221 anon. + 3 SoC)"),
        "VETO_AT2_DISRUPTION": (VERMILION, "VETO_AT2_DISRUPTION (5/270, 1.9%)"),
    }
    for verd, (col, lbl) in color_map.items():
        sub = non_ctrl[non_ctrl["at2_verdict"] == verd]
        ax2.scatter(sub["mean_path_rev"], sub["at2_jitter"], s=20, alpha=0.72, color=col, edgecolors="none", label=lbl)

    ctrl_pos = {
        "pirfenidone": (-0.54, 0.148),
        "nerandomilast": (-0.23, 0.158),
        "nintedanib": (-0.24, 0.044),
        "treprostinil": (0.04, 0.044),
    }
    for _, r in ctrls.iterrows():
        nm = str(r["pert_iname"])
        xv, yv = float(r["mean_path_rev"]), float(r["at2_disruption"])
        ax2.scatter(xv, yv, s=62, marker="*", color=DARK, zorder=6)
        tx, ty = ctrl_pos.get(nm, (xv + 0.03, yv + 0.03))
        ax2.annotate(
            nm.capitalize(),
            xy=(xv, yv),
            xytext=(tx, ty),
            arrowprops=dict(arrowstyle="-", color=DARK, lw=0.7),
            fontsize=6.8,
            fontweight="bold",
            color=DARK,
        )

    ax2.axhline(0.25, color=VERMILION, linestyle="--", linewidth=1.1)
    ax2.axhspan(0.25, 0.46, color=VERMILION, alpha=0.08)
    ax2.text(0.05, 0.285, "AT2 Veto Zone\n($>0.25$, $\\geq 3/11$)", color=VERMILION, fontsize=6.9, fontweight="bold")
    ax2.set_ylim(-0.03, 0.46)
    ax2.set_yticks([0.0, 1.0 / 11.0, 2.0 / 11.0, 3.0 / 11.0, 4.0 / 11.0])
    ax2.set_yticklabels(["0/11\n(0.00)", "1/11\n(0.09)", "2/11\n(0.18)", "3/11\n(0.27)", "4/11\n(0.36)"], fontsize=6.8)
    ax2.set_xlabel("Mean 3-lineage pathogenic reversal score", fontsize=8.0)
    ax2.set_ylabel("Healthy AT2 disruption ($\\pm 0.005$ jitter)", fontsize=7.8)
    ax2.set_title("4th-state Healthy AT2 Gate (n=274)", fontsize=8.3, pad=10)
    ax2.legend(loc="upper left", fontsize=6.0, frameon=True, framealpha=0.95)

    add_panel_labels([ax1, ax2], dx=-0.15, dy=1.06)
    save_300dpi(fig, OUT_DIR / "fig4_itgb6_at2_safe")


if __name__ == "__main__":
    make_fig3a_safe()
    make_fig4_safe()
    print("[safe-fig] EPO-safe figures generated cleanly.")
