# `cellgemma-ipf-benchmark` — IPF Single-Cell Perturbation & Alveolar Safety Benchmark

**Author:** Tomás Mallaina Montalbán — Independent Researcher ([ORCID: 0009-0000-6823-4741](https://orcid.org/0009-0000-6823-4741))  
**Methods Preprint (Zenodo):** https://doi.org/10.5281/zenodo.24980794  
**Prospective Preregistration (2027–2029 Clinical Readouts, Zenodo):** https://doi.org/10.5281/zenodo.24960478  
**License:** Apache License 2.0 ([LICENSE](LICENSE))

---

## Overview

Open-Core **Layer 1** methodology and safety benchmark for zero-shot single-cell perturbation modeling with `google/cellgemma-e4b` (pure BF16, `temperature = 0.0`) in **Idiopathic Pulmonary Fibrosis (IPF)**.

This repository contains exclusively public human single-cell lung atlas workflows, alveolar epithelial safety benchmarking, and deterministic clinical-control inference benchmarks:

1. **Four-State Subpopulation Purification & Zero-Disk External Replication:** Donor-pseudobulk purification of 4 orthogonal human lung states from Habermann *et al.* (`GSE135893`) with memory-bounded streaming external validation in Adams *et al.* (`GSE136831`, 312,928 cells, 0 bytes permanent raw disk): `CTHRC1+` myofibroblasts (ρ = 0.791, 89.0% directional concordance), `KRT17+/KRT5-` aberrant basaloid cells (ρ = 0.935, 98.3%), `Healthy AT2` pneumocytes (ρ = 0.687, 74.1%), and `SPP1+` macrophages (ρ = 0.462, 68.3%).
2. **Pulmonary `ITGB6` Audit & 4th-State `Healthy AT2` Safety Gate:** Single-cell quantification showing that the total `AT2` compartment harbors **63.7%** of all pulmonary `ITGB6+` cells (`3,356 / 5,269`) and **53.3%** of `ITGB6` UMI (`7,751 / 14,545`) in Habermann (`5.36` vs. `6.40` in Adams), motivating a mandatory 11-gene alveolar surfactant/identity safety gate (`VETO_AT2_DISRUPTION` at `>= 3/11`).
3. **Deterministic Calibration, Prefix Truncation Ablation (`k = 128 → 4096`), and `15.1×` vLLM L4 Serving:** Calibration across the expanded `n = 15` public clinical panel (`nintedanib`, `pirfenidone`, `nerandomilast`, `treprostinil`, `rentosertib` vs. 10 public negative controls; ROC-AUC = `0.900` Core ECM, `0.775` data-driven), proving 59–100% of antifibrotic ECM signal concentrates within tokens `0–384` (ρ = `0.927` vs. `k = 4096`) and `142.9 tok/s` (`2.40 s/compound`) under prefix-cached pure-BF16 vLLM on a single 24 GB NVIDIA L4 GPU.

---

## Repository Contents

- `benchmarks/`: Public benchmark JSONs (`adams_crossval.json`, `benchmarks_cellgemma.json`, `vllm_microbench_result.json`, `tanimoto_baseline_public.json` — LOO 2D ECFP4 Tanimoto baseline ROC-AUC `0.175–0.440` across clinical-control panels, confirming structural diversity `mean Tanimoto = 0.091`).
- `figures/`: Publication-grade 300-DPI figures (`fig1_lineage_purification_adams`, `fig2_truncation_ablation_controls`, `fig3a_vllm_speedup_safe`, `fig4_itgb6_at2_safe` in `.png`, `.svg`, and `.pdf`) plus figure generation script (`make_figs_safe.py`).
- `scripts/`: Layer-1 public pipeline scripts (`prep_cell_sentences.py`, `paso_1b_adams_y_ortogonal.py`, `analyze_truncation_ablation.py`, `audit_tanimoto_and_smiles_public.py`).

## Governance & Data Scope

All data, reference controls, and scripts in this repository derive strictly from public single-cell lung atlases (`GSE135893`, `GSE136831`) and public clinical control drugs. Downstream proprietary screening and translational prioritization pipelines are maintained separately under confidential IP governance.

---

## Citation

If you use this benchmark, code, or methodology, please cite the methods preprint and/or prospective preregistration:

- **Methods Preprint:** Mallaina Montalbán, T. (2026). *Zero-Shot Single-Cell Perturbation Benchmarking and Alveolar Epithelial Safety Gating for Idiopathic Pulmonary Fibrosis with CellGemma-E4B*. Zenodo. https://doi.org/10.5281/zenodo.24980794
- **Prospective Preregistration (2027–2029):** Mallaina Montalbán, T. (2026). *Prospective Single-Cell Perturbation Predictions for 2027–2029 Idiopathic Pulmonary Fibrosis Clinical Trial Readouts*. Zenodo. https://doi.org/10.5281/zenodo.24960478

```bibtex
@misc{mallaina_montalban_2026_cellgemma_ipf_preprint,
  author       = {Mallaina Montalb{\'a}n, Tom{\'a}s},
  title        = {Zero-Shot Single-Cell Perturbation Benchmarking and Alveolar Epithelial Safety Gating for Idiopathic Pulmonary Fibrosis with CellGemma-E4B},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24980794},
  url          = {https://doi.org/10.5281/zenodo.24980794}
}

@misc{mallaina_montalban_2026_cellgemma_ipf_prereg,
  author       = {Mallaina Montalb{\'a}n, Tom{\'a}s},
  title        = {Prospective Single-Cell Perturbation Predictions for 2027--2029 Idiopathic Pulmonary Fibrosis Clinical Trial Readouts},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24960478},
  url          = {https://doi.org/10.5281/zenodo.24960478}
}
```
