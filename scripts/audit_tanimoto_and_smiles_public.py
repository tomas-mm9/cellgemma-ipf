#!/usr/bin/env python3
"""Public 2D Tanimoto (ECFP4 2048-bit, LOO) baseline and SMILES canonicalization audit
for the CellGemma-E4B IPF public clinical calibration panels (Step A n=15, Step B n=10).

100% self-contained & public (zero proprietary compounds).
Outputs: benchmarks/tanimoto_baseline_public.json
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.inchi import MolToInchiKey

ROOT = Path(__file__).resolve().parents[1]

# Exact public control SMILES passed to CellGemma-E4B in Step A (n=15) and Step B (n=10)
POSITIVES: dict[str, str] = {
    "nintedanib": r"CCOC(=O)c1ccc2[nH]c(=O)/c(=C(\Nc3ccc(N(C)C(=O)Cc4ccccc4)cc3)c3ccccc3)c2c1",
    "pirfenidone": "Cc1ccc(=O)n(-c2ccccc2)c1",
    "nerandomilast": "C1CC(C1)(CO)NC2=NC(=NC3=C2S(=O)CC3)N4CCC(CC4)C5=NC=C(C=N5)Cl",
    "treprostinil": "CCCCCC(CCC1C(CC2C1CC3=C(C2)C(=CC=C3)OCC(=O)O)O)O",
    "rentosertib": "CC(C)N1C=NC(=C1C2=NC=C(N2)C(=O)NC3=CC=C(C=C3)N4CCN(CC4)C)C5=CC=C(C=C5)F",
}
NEGATIVES: dict[str, str] = {
    "acetaminophen": "CC(=O)Nc1ccc(O)cc1",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "metformin": "CN(C)C(=N)N=C(N)N",
    "loratadine": "CCOC(=O)N1CCC(=C2c3ccc(Cl)cc3CCc3cccnc32)CC1",
    "ranitidine": "CNC(=C[N+](=O)[O-])NCCSCc1ccc(CN(C)C)o1",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "diphenhydramine": "CN(C)CCOC(c1ccccc1)c1ccccc1",
    "warfarin": "CC(=O)CC(c1ccccc1)C1=C(O)c2ccccc2OC1=O",
    "propranolol": "CC(C)NCC(O)COc1cccc2ccccc12",
}
ABLATION_NEGATIVES: tuple[str, ...] = tuple(list(NEGATIVES.keys())[:5])

CLINICAL_4 = ("nintedanib", "pirfenidone", "nerandomilast", "treprostinil")
ALL_POS_5 = tuple(POSITIVES.keys())
ALL_NEG_10 = tuple(NEGATIVES.keys())
PASO_A_15 = ALL_POS_5 + ALL_NEG_10
PASO_B_10 = ALL_POS_5 + ABLATION_NEGATIVES

# PubChem CID 135423438 canonical nintedanib SMILES for sensitivity cross-check
PUBCHEM_NINTEDANIB_SMILES = "COC(=O)c1ccc2c(c1)NC(=O)/C2=C(\\Nc1ccc(N(C)C(=O)CN2CCN(C)CC2)cc1)c1ccccc1"


def roc_auc_higher_is_positive(pos_scores: list[float], neg_scores: list[float]) -> float:
    if not pos_scores or not neg_scores:
        return float("nan")
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def bootstrap_roc_auc(
    pos_scores: list[float],
    neg_scores: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    point = roc_auc_higher_is_positive(pos_scores, neg_scores)
    rng = np.random.default_rng(seed)
    p_arr = np.asarray(pos_scores, dtype=float)
    n_arr = np.asarray(neg_scores, dtype=float)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ps = rng.choice(p_arr, size=len(p_arr), replace=True)
        ns = rng.choice(n_arr, size=len(n_arr), replace=True)
        diff = ps[:, None] - ns[None, :]
        boots[b] = (np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "roc_auc": round(float(point), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "n_pos": len(pos_scores),
        "n_neg": len(neg_scores),
    }


def _evaluate_panel(
    panel_names: tuple[str, ...],
    pos_set: tuple[str, ...],
    neg_set: tuple[str, ...],
    fps: dict[str, Any],
    ref_pos_for_similarity: tuple[str, ...],
) -> dict[str, Any]:
    per_drug = {}
    for nm in panel_names:
        sims = [
            float(DataStructs.TanimotoSimilarity(fps[nm], fps[ref]))
            for ref in ref_pos_for_similarity
            if ref != nm
        ]
        per_drug[nm] = {
            "max_tanimoto_to_pos": round(max(sims), 4) if sims else 0.0,
            "mean_tanimoto_to_pos": round(float(np.mean(sims)), 4) if sims else 0.0,
        }
    res = {}
    for metric in ("max_tanimoto_to_pos", "mean_tanimoto_to_pos"):
        p_vals = [per_drug[m][metric] for m in pos_set]
        n_vals = [per_drug[m][metric] for m in neg_set]
        res[metric] = bootstrap_roc_auc(p_vals, n_vals, n_boot=2000, seed=42)
    return {"metrics": res, "per_drug_scores": per_drug}


def main() -> int:
    mols_raw = {**POSITIVES, **NEGATIVES}
    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    smiles_audit: list[dict[str, Any]] = []
    fps: dict[str, Any] = {}
    n_valid = 0
    n_canonical_exact = 0
    n_desalted_already = 0

    for nm in PASO_A_15:
        smi = mols_raw[nm]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            smiles_audit.append({"name": nm, "valid_rdkit": False})
            continue
        n_valid += 1
        can_iso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        exact_can = (smi == can_iso)
        if exact_can:
            n_canonical_exact += 1

        parent = uncharger.uncharge(lfc.choose(mol))
        Chem.SanitizeMol(parent)
        is_salted = ("." in smi) or (MolToInchiKey(parent) != MolToInchiKey(mol))
        if not is_salted:
            n_desalted_already += 1

        fps[nm] = mgen.GetFingerprint(parent)
        smiles_audit.append({
            "name": nm,
            "group": "clinical_4" if nm in CLINICAL_4 else ("ood_pos" if nm == "rentosertib" else "negative_10"),
            "in_paso_b_10": nm in PASO_B_10,
            "valid_rdkit": True,
            "exact_rdkit_canonical_match": exact_can,
            "is_desalted_parent": not is_salted,
            "has_dot_salt": "." in smi,
            "inchikey_sent": MolToInchiKey(mol),
            "smiles_sent": smi,
            "rdkit_canonical_isomeric": can_iso,
        })

    mol_nint_pc = Chem.MolFromSmiles(PUBCHEM_NINTEDANIB_SMILES)
    fp_nint_pc = mgen.GetFingerprint(mol_nint_pc)
    nint_sent_vs_pubchem_tanimoto = round(float(DataStructs.TanimotoSimilarity(fps["nintedanib"], fp_nint_pc)), 4)

    matrix: dict[str, dict[str, float]] = {
        a: {b: round(float(DataStructs.TanimotoSimilarity(fps[a], fps[b])), 4) for b in PASO_A_15}
        for a in PASO_A_15
    }

    clin_pairs = [
        {"pair": f"{a} vs {b}", "tanimoto": matrix[a][b]}
        for i, a in enumerate(CLINICAL_4)
        for b in CLINICAL_4[i + 1 :]
    ]
    clin_vals = [x["tanimoto"] for x in clin_pairs]
    clin_diversity = {
        "n_pairs": len(clin_vals),
        "mean_tanimoto": round(float(np.mean(clin_vals)), 4),
        "median_tanimoto": round(float(np.median(clin_vals)), 4),
        "max_tanimoto": round(float(max(clin_vals)), 4),
        "min_tanimoto": round(float(min(clin_vals)), 4),
        "pairs": clin_pairs,
    }

    evals = {
        "paso_b_n9_4clin_vs_5neg": _evaluate_panel(
            CLINICAL_4 + ABLATION_NEGATIVES, CLINICAL_4, ABLATION_NEGATIVES, fps, CLINICAL_4
        ),
        "paso_b_n10_4clin_vs_rest_incl_rentosertib": _evaluate_panel(
            PASO_B_10, CLINICAL_4, ("rentosertib",) + ABLATION_NEGATIVES, fps, CLINICAL_4
        ),
        "paso_b_n10_5pos_vs_5neg_ref_4clin": _evaluate_panel(
            PASO_B_10, ALL_POS_5, ABLATION_NEGATIVES, fps, CLINICAL_4
        ),
        "paso_b_n10_5pos_vs_5neg_ref_5pos": _evaluate_panel(
            PASO_B_10, ALL_POS_5, ABLATION_NEGATIVES, fps, ALL_POS_5
        ),
        "paso_a_n14_4clin_vs_10neg": _evaluate_panel(
            CLINICAL_4 + ALL_NEG_10, CLINICAL_4, ALL_NEG_10, fps, CLINICAL_4
        ),
        "paso_a_n15_4clin_vs_rest_incl_rentosertib": _evaluate_panel(
            PASO_A_15, CLINICAL_4, ("rentosertib",) + ALL_NEG_10, fps, CLINICAL_4
        ),
        "paso_a_n15_5pos_vs_10neg_ref_4clin": _evaluate_panel(
            PASO_A_15, ALL_POS_5, ALL_NEG_10, fps, CLINICAL_4
        ),
        "paso_a_n15_5pos_vs_10neg_ref_5pos": _evaluate_panel(
            PASO_A_15, ALL_POS_5, ALL_NEG_10, fps, ALL_POS_5
        ),
    }

    fps_pc = dict(fps)
    fps_pc["nintedanib"] = fp_nint_pc
    clin_vals_pc = [
        round(float(DataStructs.TanimotoSimilarity(fps_pc[a], fps_pc[b])), 4)
        for i, a in enumerate(CLINICAL_4)
        for b in CLINICAL_4[i + 1 :]
    ]
    evals_pubchem_nint = {
        "nintedanib_sent_vs_pubchem_tanimoto": nint_sent_vs_pubchem_tanimoto,
        "nintedanib_pubchem_inchikey": MolToInchiKey(mol_nint_pc),
        "clinical4_diversity_with_pubchem_nint": {
            "mean_tanimoto": round(float(np.mean(clin_vals_pc)), 4),
            "max_tanimoto": round(float(max(clin_vals_pc)), 4),
        },
        "paso_a_n14_4clin_vs_10neg_max": _evaluate_panel(
            CLINICAL_4 + ALL_NEG_10, CLINICAL_4, ALL_NEG_10, fps_pc, CLINICAL_4
        )["metrics"]["max_tanimoto_to_pos"],
        "paso_a_n15_5pos_vs_10neg_ref4_max": _evaluate_panel(
            PASO_A_15, ALL_POS_5, ALL_NEG_10, fps_pc, CLINICAL_4
        )["metrics"]["max_tanimoto_to_pos"],
        "paso_b_n9_4clin_vs_5neg_max": _evaluate_panel(
            CLINICAL_4 + ABLATION_NEGATIVES, CLINICAL_4, ABLATION_NEGATIVES, fps_pc, CLINICAL_4
        )["metrics"]["max_tanimoto_to_pos"],
    }

    out = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "public_controls_only": True,
        "fingerprint": "Morgan ECFP4 (radius=2, fpSize=2048) via rdFingerprintGenerator.GetMorganGenerator",
        "bootstrap_replicates": 2000,
        "bootstrap_seed": 42,
        "smiles_canonicalization_audit": {
            "n_total": len(PASO_A_15),
            "n_valid_rdkit": n_valid,
            "n_exact_rdkit_canonical_isomeric": n_canonical_exact,
            "n_desalted_single_parent": n_desalted_already,
            "non_canonical_drugs": [r["name"] for r in smiles_audit if not r["exact_rdkit_canonical_match"]],
            "per_compound": smiles_audit,
        },
        "clinical_4_structural_diversity": clin_diversity,
        "tanimoto_loo_roc_auc": evals,
        "sensitivity_pubchem_nintedanib": evals_pubchem_nint,
        "tanimoto_matrix_15x15": matrix,
    }

    out_path = ROOT / "benchmarks/tanimoto_baseline_public.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[tanimoto-public] OK -> {out_path} (valid={n_valid}/15, can={n_canonical_exact}/15, desalted={n_desalted_already}/15)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
