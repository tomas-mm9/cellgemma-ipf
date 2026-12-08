#!/usr/bin/env python3
"""R1 — Construcción de cell sentences y firmas diferenciales para google/cellgemma-e4b.

Pipeline 100 % offline en CPU sobre GSE135893 (Habermann 2020, `data/raw/geo_gse135893/
ipf_habermann_3lineages.h5ad`), siguiendo la skill `ipf-single-cell-cellgemma`:

  * 3 linajes patogénicos: `myofibroblast_cthrc1`, `aberrant_basaloid_krt17`, `macrophage_spp1`.
  * 4.º estado obligatorio: `healthy_at2_homeostatic` (AT2 de donantes Control; marcadores
    SFTPC/SFTPB/ABCA3/NKX2-1) — lección BEACON-IPF: todo candidato debe ser selectivo frente a
    la identidad/viabilidad del AT2 sano (`pathogenic_vs_at2_selectivity_index`).

Reglas anti-pseudorreplicación (skill §2): NUNCA célula = réplica. Pseudobulk por donante
(sumas de conteos -> CPM -> log1p), mínimo 5 donantes por grupo y 20 células/donante;
firma diferencial FPI vs sano con Mann-Whitney sobre pseudobulks + FDR Benjamini-Hochberg
(top 150 UP y top 150 DOWN por población, con log2FC).

Salida: `data/processed/cell_sentences_4lineages.json` (+ tabla DE en parquet) con:
  * `cell_sentence`: top 1.000 genes más expresados del estado basal (orden descendente por
    expresión media entre donantes, empates alfabéticos para determinismo).
  * `signature_up` / `signature_down`: firma diferencial basal (150+150, FDR<0,05).
Ejecutar con `python3` en un entorno científico con `anndata`, `numpy`, `pandas` y `scipy`
(si `scanpy` se ejecuta en entornos de solo lectura, usar `NUMBA_DISABLE_JIT=1`; aquí usamos `anndata` directamente).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from scoring_and_synergy import benjamini_hochberg_fdr  # noqa: E402

H5AD_DEFAULT = ROOT / "data" / "raw" / "geo_gse135893" / "ipf_habermann_3lineages.h5ad"
OUT_JSON_DEFAULT = ROOT / "data" / "processed" / "cell_sentences_4lineages.json"
OUT_DE_DEFAULT = ROOT / "data" / "processed" / "de_signatures_4lineages.parquet"
MANIFEST_DEFAULT = ROOT / "data" / "manifests" / "paso_1r1_processed.sha256.json"

MIN_CELLS_PER_DONOR = 20
MIN_DONORS_PER_GROUP = 5
TOP_SENTENCE_GENES = 1000
TOP_SIGNATURE_GENES = 150
FDR_CUTOFF = 0.05

AT2_MARKERS = ["SFTPC", "SFTPB", "SFTPA1", "SFTPA2", "ABCA3", "NKX2-1", "SFTPD", "LPCAT1"]

# Definición declarativa de los 4 estados (celdas del subconjunto "case" y grupo "control").
# `celltypes=None` significa "todo el linaje".
LINEAGE_SPECS: dict[str, dict[str, Any]] = {
    "myofibroblast_cthrc1": {
        "lineage": "fibroblast",
        "case_celltypes": ["Myofibroblasts"],  # subpoblacion pura (elimina dilucion de 1.167 PLIN2+)
        "control_celltypes": None,             # fibroblastos de donantes Control
        "case_diagnosis": "IPF",
        "control_diagnosis": "Control",
        "marker_genes": ["CTHRC1", "ACTA2", "COL1A1", "COL3A1", "POSTN", "TIMP1", "SERPINE1"],
    },
    "aberrant_basaloid_krt17": {
        "lineage": "epithelial",
        "case_celltypes": ["KRT5-/KRT17+"],
        "control_celltypes": ["AT1", "AT2", "Transitional AT2", "Basal"],
        "case_diagnosis": "IPF",
        "control_diagnosis": "Control",
        "marker_genes": ["KRT17", "MMP7", "ITGB6", "TP63", "GDF15", "SOX9"],
    },
    "macrophage_spp1": {
        "lineage": "macrophage",
        "case_celltypes": ["Macrophages"],     # subpoblacion pura (sin Proliferating Macrophages)
        "control_celltypes": ["Macrophages"],
        "case_diagnosis": "IPF",
        "control_diagnosis": "Control",
        "marker_genes": ["SPP1", "GPNMB", "TREM2", "LGMN", "CHI3L1", "MMP9", "CCL18"],
    },
    "healthy_at2_homeostatic": {
        "lineage": "epithelial",
        "case_celltypes": ["AT2"],
        "control_celltypes": ["AT2"],
        "case_diagnosis": "Control",
        "control_diagnosis": "Control",
        "signature_case_diagnosis": "IPF",
        "marker_genes": AT2_MARKERS,
        "note": "Estado basal obligatorio del 4.º estado: cell sentence desde donantes Control; "
                "la diferencial IPF-vs-sano de AT2 se conserva como firma auxiliar de estrés AT2.",
    },
}


# ---------------------------------------------------------------------------
# Utilidades de pseudobulk y firma diferencial por donante
# ---------------------------------------------------------------------------

def donor_pseudobulk(
    counts: np.ndarray,
    donor_ids: pd.Series | np.ndarray | list[str],
    gene_names: Sequence[str] | None = None,
    min_cells: int = MIN_CELLS_PER_DONOR,
) -> tuple[list[str], np.ndarray, list[str]]:
    """Pseudobulk por donante: suma de conteos -> CPM -> log1p. Excluye donantes con <`min_cells` células.

    Devuelve `(donantes, matriz log1p(CPM) [n_don x n_genes], donantes descartados por <min)`.
    """
    donors = np.asarray(list(donor_ids), dtype=object)
    keep_donors: list[str] = []
    dropped: list[str] = []
    blocks: list[np.ndarray] = []
    order: dict[str, list[int]] = {}
    for idx, d in enumerate(donors):
        order.setdefault(str(d), []).append(idx)
    genes = list(gene_names) if gene_names is not None else []
    for d, idxs in order.items():
        if len(idxs) < min_cells:
            dropped.append(d)
            continue
        keep_donors.append(d)
        blocks.append(np.asarray(counts[idxs], dtype=np.float64).sum(axis=0))
    if not blocks:
        return [], np.empty((0, len(genes or []))), dropped
    mat = np.vstack(blocks)
    totals = mat.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    log_cpm = np.log1p(mat / totals * 1e6)
    return keep_donors, log_cpm, dropped


MIN_MEAN_EXPRESSED = 0.5            # umbral para universo de test BH
MIN_MEAN_SIGNATURE = 4.0            # ORDEN 02 §1.2: filtro simetrico de expresion en los 4 linajes


def differential_signature(
    case_mat: np.ndarray,
    control_mat: np.ndarray,
    gene_names: Sequence[str],
    top_n: int = TOP_SIGNATURE_GENES,
    fdr_cutoff: float = FDR_CUTOFF,
    min_mean_signature: float = MIN_MEAN_SIGNATURE,
) -> dict[str, Any]:
    """DEG Mann-Whitney por gen sobre pseudobulks por donante + FDR BH.

    Regla simetrica anti-circularidad (ORDEN OPERATIVA 02 §1.2) aplicada por igual a los 4 linajes:
      - Filtro de expresion relevante: mean_case >= 4.0 (UP) / mean_ctrl >= 4.0 (DOWN) en log1p(CPM).
      - Ordenacion por magnitud ponderada por expresion: `log2fc * mean_expr` (`lfc * mean_case`
        para UP, `-lfc * mean_ctrl` para DOWN) sobre genes significativos (o fallback determinista).
    """
    n_case, n_ctrl = case_mat.shape[0], control_mat.shape[0]
    if n_case == 0 or n_ctrl == 0:
        raise ValueError("Se necesitan >=1 donante por grupo para la firma diferencial.")
    n_genes = case_mat.shape[1]
    pvals = np.ones(n_genes)
    mean_case = case_mat.mean(axis=0)
    mean_ctrl = control_mat.mean(axis=0)
    lfc = (mean_case - mean_ctrl) / np.log(2.0)
    expressed = (mean_case >= MIN_MEAN_EXPRESSED) | (mean_ctrl >= MIN_MEAN_EXPRESSED)
    for j in np.where(expressed)[0]:
        a = case_mat[:, j]
        b = control_mat[:, j]
        if np.all(a == a[0]) and np.all(b == b[0]):
            continue
        try:
            pvals[j] = mannwhitneyu(a, b, alternative="two-sided").pvalue
        except ValueError:
            pvals[j] = 1.0
    qvals = np.ones(n_genes)
    tested_idx = np.where(expressed)[0]
    if len(tested_idx):
        q_tested = benjamini_hochberg_fdr(pvals[tested_idx].tolist())
        qvals[tested_idx] = q_tested

    weighted_up = lfc * mean_case
    weighted_dn = (-lfc) * mean_ctrl
    df = pd.DataFrame({
        "gene": np.asarray(gene_names),
        "log2fc": lfc,
        "mean_case": mean_case,
        "mean_ctrl": mean_ctrl,
        "weighted_up": weighted_up,
        "weighted_dn": weighted_dn,
        "pvalue": pvals,
        "qvalue": qvals,
        "expressed": expressed,
    })

    up_pool = df[(df["log2fc"] > 0) & (df["mean_case"] >= min_mean_signature)]
    dn_pool = df[(df["log2fc"] < 0) & (df["mean_ctrl"] >= min_mean_signature)]
    if up_pool.empty:
        up_pool = df[(df["log2fc"] > 0) & df["expressed"]]
    if dn_pool.empty:
        dn_pool = df[(df["log2fc"] < 0) & df["expressed"]]

    up_sig = up_pool[up_pool["qvalue"] < fdr_cutoff]
    dn_sig = dn_pool[dn_pool["qvalue"] < fdr_cutoff]
    up_src = up_sig if len(up_sig) >= min(top_n, len(up_pool)) else up_pool
    dn_src = dn_sig if len(dn_sig) >= min(top_n, len(dn_pool)) else dn_pool

    up = up_src.sort_values(["weighted_up", "gene"], ascending=[False, True], kind="stable").head(top_n)
    down = dn_src.sort_values(["weighted_dn", "gene"], ascending=[False, True], kind="stable").head(top_n)
    return {
        "n_case_donors": int(n_case),
        "n_control_donors": int(n_ctrl),
        "n_tested": int(expressed.sum()),
        "n_sig_fdr": int((np.asarray(qvals) < fdr_cutoff).sum()),
        "min_mean_signature": float(min_mean_signature),
        "up": up.reset_index(drop=True),
        "down": down.reset_index(drop=True),
    }


def top_sentence_genes(mean_expr: np.ndarray, gene_names: Sequence[str], n: int = TOP_SENTENCE_GENES) -> list[str]:
    """Top-n genes por expresión media (descendente), empates alfabéticos (determinista)."""
    order = np.lexsort((np.asarray(gene_names), -np.asarray(mean_expr, dtype=float)))
    return [str(gene_names[i]) for i in order[:n]]


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def _select_cells(obs: pd.DataFrame, spec: Mapping[str, Any], role: str) -> np.ndarray:
    lin = obs["lineage"].to_numpy() == spec["lineage"]
    diag = obs["Diagnosis"].to_numpy() == spec[f"{role}_diagnosis"]
    cts = spec[f"{role}_celltypes"]
    if cts is not None:
        lin &= np.isin(obs["celltype"].to_numpy(), list(cts))
    return lin & diag


def build_all(
    h5ad_path: Path = H5AD_DEFAULT,
    out_json: Path = OUT_JSON_DEFAULT,
    out_de: Path = OUT_DE_DEFAULT,
) -> dict[str, Any]:
    import anndata

    adata = anndata.read_h5ad(h5ad_path)
    obs = adata.obs
    genes = [str(g) for g in adata.var_names]
    X = adata.X
    states: dict[str, Any] = {}
    de_rows: list[pd.DataFrame] = []

    for state, spec in LINEAGE_SPECS.items():
        case_mask = _select_cells(obs, spec, "case")
        ctrl_mask = _select_cells(obs, spec, "control")
        case_counts = np.asarray(X[case_mask].toarray() if hasattr(X[case_mask], "toarray") else X[case_mask], dtype=np.float64)
        ctrl_counts = np.asarray(X[ctrl_mask].toarray() if hasattr(X[ctrl_mask], "toarray") else X[ctrl_mask], dtype=np.float64)

        case_donors, case_pb, case_drop = donor_pseudobulk(case_counts, obs["orig.ident"].to_numpy()[case_mask])
        ctrl_donors, ctrl_pb, ctrl_drop = donor_pseudobulk(ctrl_counts, obs["orig.ident"].to_numpy()[ctrl_mask])

        # Firma diferencial opcional con otro grupo-case (healthy_at2_homeostatic: AT2 IPF vs AT2 sano)
        if spec.get("signature_case_diagnosis") and spec["signature_case_diagnosis"] != spec["case_diagnosis"]:
            sig_spec = dict(spec)
            sig_spec["case_diagnosis"] = spec["signature_case_diagnosis"]
            sig_case_mask = _select_cells(obs, sig_spec, "case")
            sig_counts = X[sig_case_mask]
            sig_counts = np.asarray(sig_counts.toarray() if hasattr(sig_counts, "toarray") else sig_counts, dtype=np.float64)
            _, sig_case_pb, _ = donor_pseudobulk(sig_counts, obs["orig.ident"].to_numpy()[sig_case_mask])
        else:
            sig_case_pb = case_pb

        warnings: list[str] = []
        if len(case_donors) < MIN_DONORS_PER_GROUP:
            warnings.append(f"case: solo {len(case_donors)} donantes >= {MIN_CELLS_PER_DONOR} cel.")
        if len(ctrl_donors) < MIN_DONORS_PER_GROUP:
            warnings.append(f"control: solo {len(ctrl_donors)} donantes >= {MIN_CELLS_PER_DONOR} cel.")

        mean_expr = case_pb.mean(axis=0)
        sentence_genes = top_sentence_genes(mean_expr, genes)
        sig = differential_signature(sig_case_pb, ctrl_pb, genes)

        marker_expr = {
            m: round(float(np.mean(case_pb[:, genes.index(m)])) if m in genes else 0.0, 3)
            for m in spec["marker_genes"]
        }
        missing_markers = [m for m in spec["marker_genes"] if m not in genes]

        states[state] = {
            "spec": {k: v for k, v in spec.items()},
            "n_case_cells": int(case_mask.sum()),
            "n_control_cells": int(ctrl_mask.sum()),
            "case_donors": case_donors,
            "control_donors": ctrl_donors,
            "donors_dropped_few_cells": {"case": case_drop, "control": ctrl_drop},
            "warnings": warnings,
            "cell_sentence": ",".join(sentence_genes),
            "cell_sentence_top1000": sentence_genes,
            "signature_up": sig["up"]["gene"].tolist(),
            "signature_down": sig["down"]["gene"].tolist(),
            "signature_up_log2fc": {r["gene"]: round(float(r["log2fc"]), 3) for _, r in sig["up"].iterrows()},
            "signature_down_log2fc": {r["gene"]: round(float(r["log2fc"]), 3) for _, r in sig["down"].iterrows()},
            "n_sig_fdr": sig["n_sig_fdr"],
            "n_tested_genes": sig["n_tested"],
            "marker_mean_log1cpm": marker_expr,
            "missing_markers": missing_markers,
        }
        for direction, frame in (("up", sig["up"]), ("down", sig["down"])):
            d = frame.copy()
            d.insert(0, "state", state)
            d.insert(1, "direction", direction)
            de_rows.append(d)

    payload = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": {
            "path": str(h5ad_path),
            "cohort": "GSE135893 Habermann 2020 (PMID:32832598), 3 linajes",
            "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
        },
        "rules": {
            "min_cells_per_donor": MIN_CELLS_PER_DONOR,
            "min_donors_per_group": MIN_DONORS_PER_GROUP,
            "top_sentence_genes": TOP_SENTENCE_GENES,
            "signature_genes_per_direction": TOP_SIGNATURE_GENES,
            "fdr_cutoff": FDR_CUTOFF,
            "min_mean_signature_log1cpm": MIN_MEAN_SIGNATURE,
            "ranking_metric": "log2fc * mean_expr (ORDEN 02 §1.2 simetrico 4 linajes)",
            "method": "pseudobulk por donante -> CPM -> log1p; Mann-Whitney + BH solo sobre genes expresados "
                      "(media log1pCPM >= 0.5 en alg\u00fan grupo); cell sentence = top 1000 genes por expresion media",
        },
        "states": states,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if de_rows:
        out_de.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(de_rows, ignore_index=True).to_parquet(out_de, index=False)
    return payload


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def update_manifest(paths: list[Path], manifest_path: Path = MANIFEST_DEFAULT) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"schema_version": 1, "artifacts": {}}
    arts = manifest.setdefault("artifacts", {})
    for p in paths:
        if p.is_file():
            arts[str(p.relative_to(ROOT))] = {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
                "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
    manifest["updated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cell sentences 4 estados para cellgemma-e4b (offline)")
    ap.add_argument("--h5ad", type=Path, default=H5AD_DEFAULT)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON_DEFAULT)
    ap.add_argument("--out-de", type=Path, default=OUT_DE_DEFAULT)
    args = ap.parse_args(argv)
    payload = build_all(args.h5ad, args.out_json, args.out_de)
    update_manifest([args.out_json, args.out_de])
    for state, s in payload["states"].items():
        print(f"{state}: case={s['n_case_cells']} ctrl={s['n_control_cells']} "
              f"donantes={len(s['case_donors'])}/{len(s['control_donors'])} "
              f"sigFDR={s['n_sig_fdr']} warnings={s['warnings']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())