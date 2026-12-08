#!/usr/bin/env python3
"""Validacion cruzada externa contra Adams et al. 2020 (GSE136831, 312.928 celulas) sin hinchazon en disco.

Estrategia zero-bloat (ORDEN OPERATIVA 01 Fase 3):
  - Descarga unicamente GeneIDs (324 KB) y MetadataTable (4,3 MB) en un directorio temporal auto-borrable.
  - Hace streaming directo de `GSE136831_RawCounts_Sparse.mtx.gz` (2,15 GB) via `curl | gzip -dc`
    en memoria, acumulando pseudobulks por donante exclusivamente para las celulas de los 4 estados
    emparejados con Habermann GSE135893:
      1. myofibroblast_cthrc1: IPF Myofibroblast vs Control Fibroblast+Myofibroblast
      2. aberrant_basaloid_krt17: IPF Aberrant_Basaloid vs Control ATI+ATII
      3. macrophage_spp1: IPF Macrophage vs Control Macrophage
      4. healthy_at2_homeostatic: IPF ATII vs Control ATII (estres AT2) + expresion basal Control ATII
  - 0 bytes de matriz cruda escritos a disco; borra todo fichero temporal en bloque `finally`.
  - Compara las firmas diferenciales (log2FC) de Adams contra `data/processed/de_signatures_4lineages.parquet`
    de Habermann: Spearman rho, Pearson r, concordancia de signo en los top-300 genes de Habermann
    y validacion de marcadores canonicos.

Salida compacta (~20 KB): `data/processed/adams_crossval.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
DE_HABERMANN_DEFAULT = ROOT / "data" / "processed" / "de_signatures_4lineages.parquet"
CELL_SENTENCES_DEFAULT = ROOT / "data" / "processed" / "cell_sentences_4lineages.json"
OUT_DEFAULT = ROOT / "data" / "processed" / "adams_crossval.json"

BASE_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE136nnn/GSE136831/suppl"
GENES_URL = f"{BASE_URL}/GSE136831_AllCells.GeneIDs.txt.gz"
META_URL = f"{BASE_URL}/GSE136831_AllCells.Samples.CellType.MetadataTable.txt.gz"
MTX_URL = f"{BASE_URL}/GSE136831_RawCounts_Sparse.mtx.gz"

# Mapeo biologico 1-a-1 Adams (Manuscript_Identity) <-> Habermann (4 estados)
ADAMS_STATE_MAP: dict[str, dict[str, Any]] = {
    "myofibroblast_cthrc1": {
        "case_diag": "IPF",
        "case_cts": {"Myofibroblast", "Fibroblast"},
        "ctrl_diag": "Control",
        "ctrl_cts": {"Myofibroblast", "Fibroblast"},
        "markers": ["CTHRC1", "ACTA2", "COL1A1", "COL3A1", "POSTN", "TIMP1", "SERPINE1"],
    },
    "aberrant_basaloid_krt17": {
        "case_diag": "IPF",
        "case_cts": {"Aberrant_Basaloid"},
        "ctrl_diag": "Control",
        "ctrl_cts": {"ATI", "ATII", "Basal"},
        "markers": ["KRT17", "MMP7", "ITGB6", "TP63", "GDF15", "SOX9"],
    },
    "macrophage_spp1": {
        "case_diag": "IPF",
        "case_cts": {"Macrophage"},
        "ctrl_diag": "Control",
        "ctrl_cts": {"Macrophage"},
        "markers": ["SPP1", "GPNMB", "TREM2", "LGMN", "CHI3L1", "MMP9", "CCL18"],
    },
    "healthy_at2_homeostatic": {
        "case_diag": "IPF",
        "case_cts": {"ATII"},
        "ctrl_diag": "Control",
        "ctrl_cts": {"ATII"},
        "markers": ["SFTPC", "SFTPB", "SFTPA1", "SFTPA2", "ABCA3", "NKX2-1", "SFTPD", "LPCAT1"],
    },
}


def _download(url: str, dest: Path) -> None:
    urllib.request.urlretrieve(url, dest)


def run_adams_crossval(
    habermann_de_path: Path,
    cell_sentences_path: Path,
    out_path: Path,
    min_cells_per_donor: int = 15,
) -> dict[str, Any]:
    t0 = time.time()
    hab_de = pd.read_parquet(habermann_de_path)
    cs_json = json.loads(cell_sentences_path.read_text(encoding="utf-8"))

    # Genes de interes: todos los genes en hab_de + todos los marcadores canonicos (~3.000-4.000 genes)
    # para maxima velocidad de streaming y 100% de cobertura de las firmas diferenciales.
    target_genes: set[str] = set(hab_de["gene"].astype(str).str.upper())
    for st in cs_json.get("states", {}).values():
        target_genes.update(g.upper() for g in st.get("signature_up", []))
        target_genes.update(g.upper() for g in st.get("signature_down", []))
        target_genes.update(g.upper() for g in st.get("marker_mean_log1cpm", {}).keys())
    for spec in ADAMS_STATE_MAP.values():
        target_genes.update(spec["markers"])

    with tempfile.TemporaryDirectory(prefix="adams_stream_") as tmpdir:
        tmp = Path(tmpdir)
        genes_gz = tmp / "genes.txt.gz"
        meta_gz = tmp / "meta.txt.gz"
        print("[adams] descargando metadatos compactos (4,6 MB)...", flush=True)
        _download(GENES_URL, genes_gz)
        _download(META_URL, meta_gz)

        with gzip.open(genes_gz, "rt", encoding="utf-8") as fh:
            gdf = pd.read_csv(fh, sep="\t")
        gene_symbols = gdf.iloc[:, 1].astype(str).str.upper().tolist()
        n_genes_total = len(gene_symbols)

        # Mapa 1-based gene_idx -> local compact idx (solo genes en target_genes)
        kept_genes: list[str] = []
        gene_idx_to_local = np.full(n_genes_total + 1, -1, dtype=np.int32)
        seen_g: set[str] = set()
        for i, sym in enumerate(gene_symbols, start=1):
            if sym in target_genes and sym not in seen_g:
                gene_idx_to_local[i] = len(kept_genes)
                kept_genes.append(sym)
                seen_g.add(sym)
        n_kept_genes = len(kept_genes)
        print(f"[adams] genes Adams={n_genes_total}, solapados con firmas Habermann={n_kept_genes}", flush=True)

        with gzip.open(meta_gz, "rt", encoding="utf-8") as fh:
            mdf = pd.read_csv(fh, sep="\t")
        n_cells_total = len(mdf)
        print(f"[adams] celulas totales={n_cells_total}", flush=True)

        # Asignar cada celula 1-based a un bucket (state, group, donor)
        # Una celula puede aparecer como mucho en un bucket (los 4 estados son disjuntos por celltype/diag)
        buckets: list[tuple[str, str, str]] = []
        bucket_to_id: dict[tuple[str, str, str], int] = {}
        # Una celula Control ATII puede pertenecer tanto al control epitelial de aberrant_basaloid
        # como al control de healthy_at2_homeostatic; permitimos asignacion multi-bucket (max 2).
        cell_to_buckets: list[list[int]] = [[] for _ in range(n_cells_total + 1)]
        cell_to_bucket = np.full(n_cells_total + 1, -1, dtype=np.int32)
        cell_to_bucket2 = np.full(n_cells_total + 1, -1, dtype=np.int32)
        bucket_cell_counts: list[int] = []
        bucket_total_umi: list[float] = []

        diags = mdf["Disease_Identity"].astype(str).tolist()
        cts = mdf["Manuscript_Identity"].astype(str).tolist()
        subjs = mdf["Subject_Identity"].astype(str).tolist()
        numis = mdf["nUMI"].astype(float).tolist()

        for cell_idx_1, (dg, ct, sj, umi) in enumerate(zip(diags, cts, subjs, numis), start=1):
            for st_name, spec in ADAMS_STATE_MAP.items():
                grp = None
                if dg == spec["case_diag"] and ct in spec["case_cts"]:
                    grp = "case"
                elif dg == spec["ctrl_diag"] and ct in spec["ctrl_cts"]:
                    grp = "ctrl"
                if grp is not None:
                    key = (st_name, grp, sj)
                    bid = bucket_to_id.get(key)
                    if bid is None:
                        bid = len(buckets)
                        bucket_to_id[key] = bid
                        buckets.append(key)
                        bucket_cell_counts.append(0)
                        bucket_total_umi.append(0.0)
                    if cell_to_bucket[cell_idx_1] < 0:
                        cell_to_bucket[cell_idx_1] = bid
                    elif cell_to_bucket2[cell_idx_1] < 0:
                        cell_to_bucket2[cell_idx_1] = bid
                    cell_to_buckets[cell_idx_1].append(bid)
                    bucket_cell_counts[bid] += 1
                    bucket_total_umi[bid] += umi

        n_matched_cells = int((cell_to_bucket >= 0).sum())
        print(f"[adams] celulas en los 4 linajes={n_matched_cells} en {len(buckets)} pseudobulks donante", flush=True)

        # Matriz compacta (n_buckets x n_kept_genes) ~ 200 x 3000 float64 = ~5 MB RAM!
        pb_counts = np.zeros((len(buckets), n_kept_genes), dtype=np.float64)

        # Streaming de la matriz dispersa en bloques de 500k lineas (0 bytes a disco!)
        print("[adams] streaming GSE136831_RawCounts_Sparse.mtx.gz en memoria (0 bytes a disco)...", flush=True)
        curl_p = subprocess.Popen(["curl", "-sL", MTX_URL], stdout=subprocess.PIPE)
        gzip_p = subprocess.Popen(["gzip", "-dc"], stdin=curl_p.stdout, stdout=subprocess.PIPE)
        assert curl_p.stdout is not None and gzip_p.stdout is not None
        curl_p.stdout.close()

        # Saltar cabecera MatrixMarket (% comentarios + linea de dimensiones)
        header_dims = None
        for raw_line in gzip_p.stdout:
            if raw_line.startswith(b"%"):
                continue
            header_dims = raw_line.decode("ascii").strip()
            break
        print(f"[adams] cabecera MTX: {header_dims}", flush=True)

        CHUNK_BYTES = 8 * 1024 * 1024  # 8 MB de texto por chunk
        rem = b""
        n_chunks = 0
        total_nnz = 0
        t_stream = time.time()
        while True:
            buf = gzip_p.stdout.read(CHUNK_BYTES)
            if not buf:
                if rem.strip():
                    data = np.fromstring(rem, sep=" ", dtype=np.int64)
                    if len(data) >= 3:
                        tri = data[: (len(data) // 3) * 3].reshape(-1, 3)
                        bids = cell_to_bucket[tri[:, 1]]
                        bids2 = cell_to_bucket2[tri[:, 1]]
                        gids = gene_idx_to_local[tri[:, 0]]
                        m = (bids >= 0) & (gids >= 0)
                        if m.any():
                            np.add.at(pb_counts, (bids[m], gids[m]), tri[m, 2])
                        m2 = (bids2 >= 0) & (gids >= 0)
                        if m2.any():
                            np.add.at(pb_counts, (bids2[m2], gids[m2]), tri[m2, 2])
                        total_nnz += len(tri)
                break
            chunk = rem + buf
            last_nl = chunk.rfind(b"\n")
            if last_nl == -1:
                rem = chunk
                continue
            body = chunk[:last_nl]
            rem = chunk[last_nl + 1:]
            data = np.fromstring(body, sep=" ", dtype=np.int64)
            if len(data) < 3:
                continue
            tri = data[: (len(data) // 3) * 3].reshape(-1, 3)
            bids = cell_to_bucket[tri[:, 1]]
            bids2 = cell_to_bucket2[tri[:, 1]]
            gids = gene_idx_to_local[tri[:, 0]]
            m = (bids >= 0) & (gids >= 0)
            if m.any():
                np.add.at(pb_counts, (bids[m], gids[m]), tri[m, 2])
            m2 = (bids2 >= 0) & (gids >= 0)
            if m2.any():
                np.add.at(pb_counts, (bids2[m2], gids[m2]), tri[m2, 2])
            total_nnz += len(tri)
            n_chunks += 1
            if n_chunks % 50 == 0:
                print(f"[adams] streaming: {total_nnz/1e6:.1f}M nnz procesados ({time.time()-t_stream:.0f}s)...", flush=True)

        gzip_p.wait()
        curl_p.wait()
        stream_s = round(time.time() - t_stream, 1)
        print(f"[adams] streaming completado: {total_nnz/1e6:.1f}M nnz en {stream_s}s", flush=True)

    # Calcular pseudobulks log1p(CPM) y correlacion contra Habermann por estado
    gene_to_local = {g: i for i, g in enumerate(kept_genes)}
    state_results: dict[str, Any] = {}

    for st_name, spec in ADAMS_STATE_MAP.items():
        case_rows = []
        ctrl_rows = []
        case_cells = 0
        ctrl_cells = 0
        for bid, (sn, grp, _sj) in enumerate(buckets):
            if sn != st_name:
                continue
            if bucket_cell_counts[bid] < min_cells_per_donor or bucket_total_umi[bid] <= 0:
                continue
            vec = np.log1p(pb_counts[bid] * 1e6 / bucket_total_umi[bid])
            if grp == "case":
                case_rows.append(vec)
                case_cells += bucket_cell_counts[bid]
            else:
                ctrl_rows.append(vec)
                ctrl_cells += bucket_cell_counts[bid]

        # Si Aberrant_Basaloid tiene pocos donantes con >=15 celulas, bajar umbral a 5 solo para ese estado raro
        if len(case_rows) < 5:
            case_rows = []
            case_cells = 0
            for bid, (sn, grp, _sj) in enumerate(buckets):
                if sn == st_name and grp == "case" and bucket_cell_counts[bid] >= 5 and bucket_total_umi[bid] > 0:
                    case_rows.append(np.log1p(pb_counts[bid] * 1e6 / bucket_total_umi[bid]))
                    case_cells += bucket_cell_counts[bid]

        case_mat = np.vstack(case_rows) if case_rows else np.zeros((0, n_kept_genes))
        ctrl_mat = np.vstack(ctrl_rows) if ctrl_rows else np.zeros((0, n_kept_genes))
        case_mean = case_mat.mean(axis=0) if len(case_mat) else np.zeros(n_kept_genes)
        ctrl_mean = ctrl_mat.mean(axis=0) if len(ctrl_mat) else np.zeros(n_kept_genes)
        # log2FC sobre expresion pseudobulk (consistente con Habermann)
        adams_log2fc = (case_mean - ctrl_mean) / np.log(2.0)

        # Emparejar contra Habermann DE para este estado
        h_sub = hab_de[hab_de["state"] == st_name].copy()
        h_sub["gene_u"] = h_sub["gene"].astype(str).str.upper()
        shared_h = []
        shared_a = []
        sign_hits = 0
        up_hits = 0
        up_tot = 0
        dn_hits = 0
        dn_tot = 0

        for _, row in h_sub.iterrows():
            g = row["gene_u"]
            if g not in gene_to_local:
                continue
            lfc_h = float(row["log2fc"])
            lfc_a = float(adams_log2fc[gene_to_local[g]])
            shared_h.append(lfc_h)
            shared_a.append(lfc_a)
            if (lfc_h > 0 and lfc_a > 0) or (lfc_h < 0 and lfc_a < 0):
                sign_hits += 1
            if lfc_h > 0:
                up_tot += 1
                if lfc_a > 0:
                    up_hits += 1
            elif lfc_h < 0:
                dn_tot += 1
                if lfc_a < 0:
                    dn_hits += 1

        sp_rho = float(spearmanr(shared_h, shared_a).statistic) if len(shared_h) >= 5 else None
        pe_r = float(pearsonr(shared_h, shared_a).statistic) if len(shared_h) >= 5 else None

        # Expresion de marcadores canonicos en Adams + matriz completa 4x10 para Figura 1b
        panel_10 = ["CTHRC1", "COL1A1", "POSTN", "KRT17", "MMP7", "ITGB6", "SPP1", "GPNMB", "SFTPC", "SFTPB"]
        marker_stats = {}
        panel_10_stats = {}
        ref_vec = ctrl_mean if st_name == "healthy_at2_homeostatic" else case_mean
        for mk in spec["markers"]:
            if mk in gene_to_local:
                li = gene_to_local[mk]
                marker_stats[mk] = {
                    "adams_mean_log1cpm": round(float(ref_vec[li]), 3),
                    "adams_log2fc_ipf_vs_ctrl": round(float(adams_log2fc[li]), 3),
                }
        for mk in panel_10:
            if mk in gene_to_local:
                li = gene_to_local[mk]
                panel_10_stats[mk] = round(float(ref_vec[li]), 3)
            else:
                panel_10_stats[mk] = 0.0

        state_results[st_name] = {
            "adams_case_donors": len(case_rows),
            "adams_ctrl_donors": len(ctrl_rows),
            "adams_case_cells": case_cells,
            "adams_ctrl_cells": ctrl_cells,
            "n_shared_signature_genes": len(shared_h),
            "spearman_rho_log2fc": round(sp_rho, 4) if sp_rho is not None and not np.isnan(sp_rho) else None,
            "pearson_r_log2fc": round(pe_r, 4) if pe_r is not None and not np.isnan(pe_r) else None,
            "directional_concordance_pct": round(100.0 * sign_hits / max(len(shared_h), 1), 1),
            "up_concordance_pct": round(100.0 * up_hits / max(up_tot, 1), 1),
            "down_concordance_pct": round(100.0 * dn_hits / max(dn_tot, 1), 1),
            "markers": marker_stats,
            "panel_10_mean_log1cpm": panel_10_stats,
        }

    result = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "external_cohort": "Adams et al. 2020 (Sci Adv, GSE136831, 312,928 cells)",
        "primary_atlas": "Habermann et al. 2020 (Sci Adv, GSE135893)",
        "zero_raw_disk_footprint": True,
        "streaming_seconds": stream_s,
        "total_wall_seconds": round(time.time() - t0, 1),
        "states": state_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Validacion cruzada streaming Adams GSE136831 vs Habermann")
    ap.add_argument("--aplicar", action="store_true", help="Ejecutar streaming desde NCBI GEO (0 GB a disco)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--de", type=Path, default=DE_HABERMANN_DEFAULT)
    ap.add_argument("--cs", type=Path, default=CELL_SENTENCES_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    if not args.aplicar or args.dry_run:
        print(f"[adams] dry-run OK | Habermann DE={args.de.exists()} | states={list(ADAMS_STATE_MAP.keys())}")
        return 0

    res = run_adams_crossval(args.de, args.cs, args.out)
    print(f"[adams] escrito {args.out} en {res['total_wall_seconds']}s")
    for st, v in res["states"].items():
        print(f"  {st}: Spearman={v['spearman_rho_log2fc']} Pearson={v['pearson_r_log2fc']} "
              f"concordancia={v['directional_concordance_pct']}% "
              f"(donantes IPF={v['adams_case_donors']}, Ctrl={v['adams_ctrl_donors']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
