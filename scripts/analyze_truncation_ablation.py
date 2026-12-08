#!/usr/bin/env python3
"""Paso C (ORDEN OPERATIVA 01B): Ablacion de truncado de prefijos offline en CPU (0 CCU).

Corta las salidas greedy (temperature=0.0) de 4096 tokens de google/cellgemma-e4b en los prefijos
k in {128, 256, 384, 512, 768, 1024, 2048, 4096} sobre el linaje ancla CTHRC1+ y calcula:
  1. Correlacion de Spearman y Pearson frente al reversal_score completo de 4096 tokens.
  2. ROC-AUC (5 controles positivos vs 5 negativos) y ranking/percentil individual de los 5 positivos
     (nintedanib, pirfenidone, nerandomilast, treprostinil, rentosertib).
  3. Regla automatica de seleccion de k optimo entre {384, 512, 768} (menor k con Spearman >= 0.90
     y mejor equilibrio AUC vs latencia/compuesto).

Guarda toda la telemetria y tabla publicable (0 candidatos confidenciales) en:
  research/benchmarks_cellgemma.json
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PREFIX_GRID: tuple[int, ...] = (128, 256, 384, 512, 768, 1024, 2048, 4096)
DECISION_CANDIDATES: tuple[int, ...] = (384, 512, 768)
DEFAULT_CCU_PER_HOUR = 2.73  # tasa L4 medida 2026-12-06
DEFAULT_LINEAGES = 4  # CTHRC1+, KRT17+/KRT5-, SPP1+, AT2 sano


def parse_degs(txt: str) -> tuple[list[str], list[str]]:
    up = [w[1:].upper() for w in txt.split() if w.startswith("+") and len(w) > 1]
    dn = [w[1:].upper() for w in txt.split() if w.startswith("-") and len(w) > 1]
    return up, dn


def rank_enrichment(gene_set: list[str], ranked: list[str]) -> float:
    if not gene_set or not ranked:
        return 0.0
    n = len(ranked)
    pos: dict[str, int] = {}
    for i, g in enumerate(ranked):
        if g not in pos:
            pos[g] = i
    hits = sorted(pos[g] for g in gene_set if g in pos)
    if not hits:
        return 0.0
    t = len(hits)
    a = max((i + 1) / t - (p + 1) / n for i, p in enumerate(hits))
    b = max((p + 1) / n - i / t for i, p in enumerate(hits))
    return a if a >= b else -b


def reversal_score(up: list[str], dn: list[str], disease_up: list[str], disease_down: list[str]) -> float:
    ranked = up + list(reversed(dn))
    return 0.5 * (rank_enrichment(disease_up, ranked) - rank_enrichment(disease_down, ranked))


def _average_ranks(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for idx in range(i, j + 1):
            ranks[order[idx]] = avg_r
        i = j + 1
    return ranks


def pearson_corr(x: list[float], y: list[float]) -> float | None:
    if len(x) != len(y) or len(x) < 2:
        return None
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    dx = [v - mx for v in x]
    dy = [v - my for v in y]
    vx = sum(a * a for a in dx)
    vy = sum(b * b for b in dy)
    if vx <= 0.0 or vy <= 0.0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / math.sqrt(vx * vy)


def spearman_corr(x: list[float], y: list[float]) -> float | None:
    if len(x) != len(y) or len(x) < 2:
        return None
    return pearson_corr(_average_ranks(x), _average_ranks(y))


def roc_auc_lower_is_positive(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """ROC-AUC donde scores mas negativos indican mayor reversion antifibrotica."""
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p < n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def _slice_output_for_k(entry: dict[str, Any], k: int) -> str:
    """Usa el prefijo exacto decodificado por el tokenizer en la VM si existe; fallback por palabras."""
    prefixes = entry.get("prefix_texts") or {}
    if str(k) in prefixes:
        return str(prefixes[str(k)])
    raw = str(entry.get("raw_text") or "")
    words = raw.split()
    return " ".join(words[:k])


def _estimate_seconds_per_compound(
    k: int,
    paso_a_tele: dict[str, Any],
    paso_b_tele: dict[str, Any],
    k_a: int = 384,
    k_b: int = 4096,
) -> float | None:
    """Ajuste lineal t(k) = t_prefill + k / decode_tps a partir de Paso A (384) y Paso B (4096)."""
    sa = paso_a_tele.get("seconds_per_compound")
    sb = paso_b_tele.get("seconds_per_compound")
    if isinstance(sa, (int, float)) and isinstance(sb, (int, float)) and sb > sa and k_b > k_a:
        slope = (sb - sa) / (k_b - k_a)
        intercept = max(0.0, sa - slope * k_a)
        return round(intercept + slope * k, 3)
    tps = paso_b_tele.get("tokens_per_second") or paso_a_tele.get("tokens_per_second")
    if isinstance(tps, (int, float)) and tps > 0:
        return round(k / tps, 3)
    if isinstance(sa, (int, float)) and sa > 0:
        return round(sa * (k / max(k_a, 1)), 3)
    return None


def compute_ablation(
    humo_result: dict[str, Any],
    disease_up: list[str],
    disease_down: list[str],
    ccu_per_hour: float = DEFAULT_CCU_PER_HOUR,
    n_lineages: int = DEFAULT_LINEAGES,
) -> dict[str, Any]:
    """Ejecuta Paso C completo sobre el JSON emitido por paso_2_humo_cellgemma.py."""
    paso_a = humo_result.get("paso_a") or {}
    paso_b = humo_result.get("paso_b") or {}
    outputs_b: dict[str, dict[str, Any]] = paso_b.get("outputs") or {}
    if not outputs_b:
        raise ValueError("paso_b.outputs esta vacio; no se puede ejecutar la ablacion 128..4096.")

    positives_list = list(paso_b.get("positives") or humo_result.get("positives") or [])
    pos_set = set(positives_list)
    mol_names = list(outputs_b.keys())
    neg_names = [m for m in mol_names if m not in pos_set]
    pos_names = [m for m in mol_names if m in pos_set]

    paso_a_tele = paso_a.get("telemetry") or humo_result.get("telemetry") or {}
    paso_b_tele = paso_b.get("telemetry") or {}
    k_a = int(paso_a.get("max_new_tokens") or humo_result.get("max_new_tokens") or 384)
    k_b = int(paso_b.get("max_new_tokens") or 4096)

    # 1. Scores por prefijo k
    scores_by_k: dict[int, dict[str, dict[str, Any]]] = {}
    for k in PREFIX_GRID:
        per_mol: dict[str, dict[str, Any]] = {}
        for m in mol_names:
            txt = _slice_output_for_k(outputs_b[m], k)
            up, dn = parse_degs(txt)
            sc = round(reversal_score(up, dn, disease_up, disease_down), 4)
            per_mol[m] = {
                "reversal_score": sc,
                "n_up": len(up),
                "n_down": len(dn),
                "n_degs": len(up) + len(dn),
                "group": "positive" if m in pos_set else "negative",
            }
        scores_by_k[k] = per_mol

    ref_scores = [scores_by_k[4096][m]["reversal_score"] for m in mol_names]

    # 2. Tabla de ablacion 128 -> 4096
    ablation_table: list[dict[str, Any]] = []
    for k in PREFIX_GRID:
        cur = scores_by_k[k]
        vec = [cur[m]["reversal_score"] for m in mol_names]
        sp = spearman_corr(vec, ref_scores)
        pe = pearson_corr(vec, ref_scores)
        p_scores = [cur[m]["reversal_score"] for m in pos_names]
        n_scores = [cur[m]["reversal_score"] for m in neg_names]
        auc = roc_auc_lower_is_positive(p_scores, n_scores)

        # Ranking individual (1 = mas negativo / mayor reversion antifibrotica)
        avg_ranks = _average_ranks(vec)
        rank_map = {m: avg_ranks[i] for i, m in enumerate(mol_names)}
        n_total = len(mol_names)
        positive_rankings = {}
        for m in pos_names:
            rk = rank_map[m]
            positive_rankings[m] = {
                "reversal_score": cur[m]["reversal_score"],
                "rank": round(rk, 2),
                "out_of": n_total,
                "rank_percentile": round(100.0 * rk / n_total, 1),
                "n_up": cur[m]["n_up"],
                "n_down": cur[m]["n_down"],
            }

        est_spc = _estimate_seconds_per_compound(k, paso_a_tele, paso_b_tele, k_a=k_a, k_b=k_b)

        ablation_table.append({
            "k": k,
            "spearman_vs_4096": round(sp, 4) if sp is not None else None,
            "pearson_vs_4096": round(pe, 4) if pe is not None else None,
            "roc_auc": round(auc, 4) if auc is not None else None,
            "positives_strictly_below_negatives": bool(p_scores and n_scores and max(p_scores) < min(n_scores)),
            "mean_positive_score": round(sum(p_scores) / len(p_scores), 4) if p_scores else None,
            "mean_negative_score": round(sum(n_scores) / len(n_scores), 4) if n_scores else None,
            "positive_rankings": positive_rankings,
            "estimated_seconds_per_compound": est_spc,
        })

    # 3. Verificacion determinista Paso A (384) vs prefijo 384 de Paso B (4096)
    determinism_check = {}
    paso_a_scores = (paso_a.get("scores") or humo_result.get("scores") or {})
    diffs = {}
    for m in mol_names:
        if m in paso_a_scores:
            sa = paso_a_scores[m]["stage1"]["reversal_score"]
            sb384 = scores_by_k[384][m]["reversal_score"]
            diffs[m] = round(abs(sa - sb384), 6)
    determinism_check = {
        "n_compared": len(diffs),
        "max_abs_diff_384_vs_4096_prefix": max(diffs.values()) if diffs else None,
        "exact_match": bool(diffs) and all(v == 0.0 for v in diffs.values()),
    }

    # 4. Paso A completo (15 moleculas: 5 pos vs 10 neg)
    paso_a_pos = [paso_a_scores[m]["stage1"]["reversal_score"] for m in pos_names if m in paso_a_scores]
    paso_a_neg = [
        v["stage1"]["reversal_score"] for m, v in paso_a_scores.items() if m not in pos_set
    ]
    paso_a_auc_15 = roc_auc_lower_is_positive(paso_a_pos, paso_a_neg)

    # 5. Regla de decision automatica de prefijo optimo (Paso C)
    by_k = {row["k"]: row for row in ablation_table}
    eligible = [
        k for k in DECISION_CANDIDATES
        if by_k[k]["spearman_vs_4096"] is not None and by_k[k]["spearman_vs_4096"] >= 0.90
    ]
    if eligible:
        chosen_k = eligible[0]
        # Si un k superior en {384, 512, 768} mejora ROC-AUC en >= 0.05 puntos, lo preferimos
        best_auc_k = max(eligible, key=lambda kk: (by_k[kk]["roc_auc"] or 0.0, -kk))
        if (by_k[best_auc_k]["roc_auc"] or 0.0) - (by_k[chosen_k]["roc_auc"] or 0.0) >= 0.05:
            chosen_k = best_auc_k
            reason = (
                f"k={chosen_k} conserva Spearman={by_k[chosen_k]['spearman_vs_4096']} >= 0.90 frente a 4096 "
                f"y mejora ROC-AUC en >=0.05 respecto a k={eligible[0]} "
                f"({by_k[chosen_k]['roc_auc']} vs {by_k[eligible[0]]['roc_auc']})."
            )
        else:
            reason = (
                f"Menor k en {{384, 512, 768}} con Spearman >= 0.90 frente a 4096 "
                f"(Spearman={by_k[chosen_k]['spearman_vs_4096']}, ROC-AUC={by_k[chosen_k]['roc_auc']})."
            )
        decision_status = "selected"
    else:
        above_90_any = [
            row["k"] for row in ablation_table
            if row["spearman_vs_4096"] is not None and row["spearman_vs_4096"] >= 0.90
        ]
        chosen_k = above_90_any[0] if above_90_any else 4096
        decision_status = "requires_review_above_768"
        reason = (
            f"Ningun k en {{384, 512, 768}} alcanzo Spearman >= 0.90 frente a 4096; "
            f"primer prefijo >= 0.90 es k={chosen_k}. Requiere revision de prefijo."
        )

    chosen_row = by_k[chosen_k]
    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "ORDEN_OPERATIVA_01B_PASO_C",
        "model": humo_result.get("model", "google/cellgemma-e4b"),
        "precision": humo_result.get("precision", "bf16"),
        "temperature": 0.0,
        "gpu": humo_result.get("gpu", "?"),
        "engine": humo_result.get("engine", "?"),
        "anchor_lineage": humo_result.get("population", "myofibroblast_cthrc1"),
        "public_controls_only": True,
        "ccu_accounting": {
            "measured_ccu_rate_per_hour": ccu_per_hour,
            "ccu_spent_humo_total": humo_result.get("ccu_spent_measured"),
            "wall_seconds_total": humo_result.get("wall_seconds"),
            "usage_before": humo_result.get("usage_before", ""),
            "usage_after": humo_result.get("usage_after", ""),
        },
        "hardware_telemetry": {
            "paso_a_384_15mols": paso_a_tele,
            "paso_b_4096_10mols": paso_b_tele,
            "paso_a_roc_auc_5pos_vs_10neg": round(paso_a_auc_15, 4) if paso_a_auc_15 is not None else None,
        },
        "greedy_determinism_check": determinism_check,
        "ablation_table": ablation_table,
        "prefix_recommendation": {
            "status": decision_status,
            "optimal_k": chosen_k,
            "reason": reason,
            "spearman_vs_4096": chosen_row["spearman_vs_4096"],
            "pearson_vs_4096": chosen_row["pearson_vs_4096"],
            "roc_auc_10mols": chosen_row["roc_auc"],
            "r2_gate_auc_ge_075": bool(chosen_row["roc_auc"] is not None and chosen_row["roc_auc"] >= 0.75),
            "throughput_summary": {
                "n_lineages": n_lineages,
                "estimated_seconds_per_compound": chosen_row["estimated_seconds_per_compound"],
            },
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Paso C: ablacion offline de truncado 128..4096 en CPU (0 CCU)")
    ap.add_argument("--humo", type=Path, default=ROOT / "data/processed/prueba_humo_resultado.json")
    ap.add_argument("--sig", type=Path, default=ROOT / "data/processed/fpi_signatures.json")
    ap.add_argument("--out", type=Path, default=ROOT / "research/benchmarks_cellgemma.json")
    ap.add_argument("--ccu-rate", type=float, default=DEFAULT_CCU_PER_HOUR)
    args = ap.parse_args()

    humo = json.loads(args.humo.read_text(encoding="utf-8"))
    sig = json.loads(args.sig.read_text(encoding="utf-8"))
    pop = sig["populations"][humo.get("population", "myofibroblast_cthrc1")]
    up = [g.upper() for g in pop["signature_up"]]
    dn = [g.upper() for g in pop["signature_down"]]

    bench = compute_ablation(humo, up, dn, ccu_per_hour=args.ccu_rate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")

    rec = bench["prefix_recommendation"]
    print(f"[ablation] escrito {args.out}")
    print(f"[ablation] k_optimo={rec['optimal_k']} ({rec['status']}) | "
          f"Spearman={rec['spearman_vs_4096']} | ROC-AUC={rec['roc_auc_10mols']} | "
          f"latencia={rec['throughput_summary']['estimated_seconds_per_compound']} s/comp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
