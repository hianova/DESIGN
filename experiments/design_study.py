#!/usr/bin/env python3
"""DESIGN Empirical Study: INFO (Algorithmic MDL) vs BLOOM (Metal 3 Tectonic-Spatial GPU).

Evaluates 40 Curated Design & Craft items (10 Architecture, 10 Fashion, 10 Spatial Interiors,
10 Landscape Gardens) vs 40 Everyday Uncurated Controls, plus 16 Zero-Shot Ceramic & Industrial
Craft holdouts. Saves full metrics to build/design_study_results.json.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import random
import subprocess
import tempfile
import time
from typing import Dict, List, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKSPACE_PARENT = ROOT.parent
INFO_BIN = pathlib.Path(os.environ.get("INFO_BIN", str(WORKSPACE_PARENT / "INFO" / "build" / "info")))
DESIGN_CLI = ROOT / "build" / "design_cli"
DESIGN_METAL = ROOT / "build" / "design_metal_vision"
SHADER_PATH = ROOT / "shaders" / "design_bloom.metal"
MANIFEST_PATH = ROOT / "docs" / "CORPUS_MANIFEST.json"
CORPUS_DIR = ROOT / "build" / "corpus"
OUT_JSON = ROOT / "build" / "design_study_results.json"

INFO_FEATURES = [
    "info_bpb_32",
    "info_bpb_64",
    "info_bpb_128",
    "info_bpb_256",
    "info_scale_gap",
    "info_fg_bg_gap",
    "info_ncd_fg_bg",
    "info_mirror_ncd",
    "info_v_ncd",
    "info_causal_v",
    "info_mirror_gap",
]

BLOOM_FEATURES = [
    "bloom_bilateral_sym",
    "bloom_ortho_align",
    "bloom_grad_coherence",
    "bloom_prop_balance",
    "bloom_neg_space_ratio",
    "bloom_edge_gini",
    "bloom_focus_ratio",
    "bloom_palette_entropy",
    "bloom_tonal_span",
    "bloom_mean_sat",
]

PILLARS = ["architecture", "fashion", "spatial", "landscape"]


def info_eval_bpb(bin_path: pathlib.Path, out_json: pathlib.Path) -> float:
    subprocess.run(
        [str(INFO_BIN), "eval-bpb", str(bin_path), "--out-json", str(out_json)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    d = json.loads(out_json.read_text(encoding="utf-8"))
    orig = max(1, int(d["orig_bytes"]))
    bits = float(d["total_bits_q12"]) / 4096.0
    return bits / float(orig)


def info_ncd(a_path: pathlib.Path, b_path: pathlib.Path, out_json: pathlib.Path) -> float:
    subprocess.run(
        [str(INFO_BIN), "ncd", str(a_path), str(b_path), "--out-json", str(out_json)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    d = json.loads(out_json.read_text(encoding="utf-8"))
    la = float(d["la_bits_q12"])
    lb = float(d["lb_bits_q12"])
    lb_a = float(d["lb_given_a_bits_q12"])
    la_b = float(d["la_given_b_bits_q12"])
    denom = max(1.0, max(la, lb))
    return max(0.0, max(lb_a, la_b) / denom)


def info_causal_mdl(x_path: pathlib.Path, y_path: pathlib.Path, out_json: pathlib.Path) -> float:
    proc = subprocess.run(
        [str(INFO_BIN), "causal-mdl", str(x_path), str(y_path), "--out-json", str(out_json)],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0 or not out_json.is_file():
        return 0.0
    d = json.loads(out_json.read_text(encoding="utf-8"))
    fwd = float(d["fwd_xy_bytes"])
    rev = float(d["rev_yx_bytes"])
    pairs = max(1.0, float(d["pairs"]))
    return (rev - fwd) / pairs


def extract_info_features(rgb_path: pathlib.Path, tmpdir: pathlib.Path) -> Dict[str, float]:
    sdir = tmpdir / "streams"
    sdir.mkdir(parents=True, exist_ok=True)
    cli_json = tmpdir / "cli.json"
    subprocess.run(
        [str(DESIGN_CLI), "extract", str(rgb_path), str(sdir), str(cli_json)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    ring0 = json.loads(cli_json.read_text(encoding="utf-8"))

    b32 = info_eval_bpb(sdir / "hilbert_y32.bin", tmpdir / "y32.json")
    b64 = info_eval_bpb(sdir / "hilbert_y64.bin", tmpdir / "y64.json")
    b128 = info_eval_bpb(sdir / "hilbert_y128.bin", tmpdir / "y128.json")
    b256 = info_eval_bpb(sdir / "hilbert_y256.bin", tmpdir / "y256.json")
    bfg = info_eval_bpb(sdir / "center_fg.bin", tmpdir / "fg.json")
    bbg = info_eval_bpb(sdir / "surround_bg.bin", tmpdir / "bg.json")

    ncd_fg_bg = info_ncd(sdir / "center_fg.bin", sdir / "surround_bg.bin", tmpdir / "ncd_fgbg.json")
    mirror_ncd = info_ncd(sdir / "left_half.bin", sdir / "mirror_right_half.bin", tmpdir / "ncd_mir.json")
    v_ncd = info_ncd(sdir / "upper_half.bin", sdir / "lower_half.bin", tmpdir / "ncd_vert.json")
    causal_v = info_causal_mdl(sdir / "lower_half.bin", sdir / "upper_half.bin", tmpdir / "causal_v.json")

    return {
        "info_bpb_32": b32,
        "info_bpb_64": b64,
        "info_bpb_128": b128,
        "info_bpb_256": b256,
        "info_scale_gap": b256 - b32,
        "info_fg_bg_gap": bfg - bbg,
        "info_ncd_fg_bg": ncd_fg_bg,
        "info_mirror_ncd": mirror_ncd,
        "info_v_ncd": v_ncd,
        "info_causal_v": causal_v,
        "info_mirror_gap": v_ncd - mirror_ncd,
        "ring0_bilateral_sym": float(ring0["bilateral_sym_q16"]) / 65536.0,
        "ring0_edge_gini": float(ring0["edge_gini_q16"]) / 65536.0,
    }


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda kv: kv[0])
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def cohen_d(pos: Sequence[float], neg: Sequence[float]) -> float:
    mp = sum(pos) / len(pos)
    mn = sum(neg) / len(neg)
    vp = sum((x - mp) ** 2 for x in pos) / max(1, len(pos) - 1)
    vn = sum((x - mn) ** 2 for x in neg) / max(1, len(neg) - 1)
    pooled = math.sqrt(((len(pos) - 1) * vp + (len(neg) - 1) * vn) / max(1, len(pos) + len(neg) - 2))
    return (mp - mn) / pooled if pooled > 1e-12 else 0.0


def perm_p_value(pos: Sequence[float], neg: Sequence[float], n_perm: int = 2000, seed: int = 20261201) -> float:
    rng = random.Random(seed)
    obs = abs((sum(pos) / len(pos)) - (sum(neg) / len(neg)))
    combined = list(pos) + list(neg)
    np = len(pos)
    exceed = 0
    for _ in range(n_perm):
        rng.shuffle(combined)
        d = abs((sum(combined[:np]) / np) - (sum(combined[np:]) / len(neg)))
        if d >= obs - 1e-12:
            exceed += 1
    return (exceed + 1.0) / float(n_perm + 1)


def fit_predict_logistic(
    train_x: List[List[float]],
    train_y: List[int],
    test_x: List[List[float]],
    l2: float = 1.5,
    steps: int = 320,
    lr: float = 0.12,
) -> List[float]:
    n = len(train_x)
    d = len(train_x[0])
    means = [sum(row[j] for row in train_x) / n for j in range(d)]
    stds = [
        max(1e-6, math.sqrt(sum((row[j] - means[j]) ** 2 for row in train_x) / n))
        for j in range(d)
    ]
    tx = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in train_x]
    vx = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in test_x]

    w = [0.0] * d
    b = 0.0
    for _ in range(steps):
        gw = [0.0] * d
        gb = 0.0
        for row, y in zip(tx, train_y):
            z = max(-20.0, min(20.0, b + sum(wj * xj for wj, xj in zip(w, row))))
            p = 1.0 / (1.0 + math.exp(-z))
            err = p - float(y)
            gb += err
            for j in range(d):
                gw[j] += err * row[j]
        for j in range(d):
            w[j] -= lr * (gw[j] / n + (l2 / n) * w[j])
        b -= lr * (gb / n)

    probs = []
    for row in vx:
        z = max(-20.0, min(20.0, b + sum(wj * xj for wj, xj in zip(w, row))))
        probs.append(1.0 / (1.0 + math.exp(-z)))
    return probs


def eval_loocv_and_5fold(records: List[Dict[str, object]], feat_names: List[str]) -> Dict[str, object]:
    X = [[float(r[f]) for f in feat_names] for r in records]
    Y = [int(r["label"]) for r in records]
    n = len(records)

    loo_probs = [0.0] * n
    for i in range(n):
        tr_x = [X[k] for k in range(n) if k != i]
        tr_y = [Y[k] for k in range(n) if k != i]
        loo_probs[i] = fit_predict_logistic(tr_x, tr_y, [X[i]])[0]
    loo_acc = sum(1 for p, y in zip(loo_probs, Y) if (1 if p >= 0.5 else 0) == y) / float(n)
    loo_auc = roc_auc(loo_probs, Y)

    # Stratified 5-Fold CV (stratify by pillar+control so each fold gets 2 per pillar + 8 controls)
    rng = random.Random(20261201)
    folds: List[List[int]] = [[] for _ in range(5)]
    groups: Dict[str, List[int]] = {}
    for idx, r in enumerate(records):
        groups.setdefault(str(r["pillar"]), []).append(idx)
    for _, idxs in sorted(groups.items()):
        shuffled = list(idxs)
        rng.shuffle(shuffled)
        for pos, idx in enumerate(shuffled):
            folds[pos % 5].append(idx)

    kf_probs = [0.0] * n
    for f_i in range(5):
        test_set = set(folds[f_i])
        tr_x = [X[k] for k in range(n) if k not in test_set]
        tr_y = [Y[k] for k in range(n) if k not in test_set]
        te_idx = folds[f_i]
        preds = fit_predict_logistic(tr_x, tr_y, [X[k] for k in te_idx])
        for k, pr in zip(te_idx, preds):
            kf_probs[k] = pr
    kf_acc = sum(1 for p, y in zip(kf_probs, Y) if (1 if p >= 0.5 else 0) == y) / float(n)
    kf_auc = roc_auc(kf_probs, Y)

    return {
        "features": feat_names,
        "loocv_acc": round(loo_acc, 4),
        "loocv_auc": round(loo_auc, 4),
        "cv5_acc": round(kf_acc, 4),
        "cv5_auc": round(kf_auc, 4),
        "loocv_probs": [round(p, 4) for p in loo_probs],
        "cv5_probs": [round(p, 4) for p in kf_probs],
    }


def compute_feature_stats(
    pos_rows: List[Dict[str, object]],
    neg_rows: List[Dict[str, object]],
    n_perm: int = 2000,
) -> List[Dict[str, object]]:
    combined = pos_rows + neg_rows
    labels = [1] * len(pos_rows) + [0] * len(neg_rows)
    stats: List[Dict[str, object]] = []
    for engine, feats in (("INFO", INFO_FEATURES), ("BLOOM", BLOOM_FEATURES)):
        for f in feats:
            pv = [float(r[f]) for r in pos_rows]
            nv = [float(r[f]) for r in neg_rows]
            all_v = [float(r[f]) for r in combined]
            mp = sum(pv) / len(pv)
            mn = sum(nv) / len(nv)
            sp = math.sqrt(sum((x - mp) ** 2 for x in pv) / len(pv))
            sn = math.sqrt(sum((x - mn) ** 2 for x in nv) / len(nv))
            d_val = cohen_d(pv, nv)
            auc_raw = roc_auc(all_v, labels)
            auc_best = max(auc_raw, 1.0 - auc_raw)
            p_val = perm_p_value(pv, nv, n_perm=n_perm)
            stats.append(
                {
                    "engine": engine,
                    "feature": f,
                    "design_mean": round(mp, 4),
                    "design_std": round(sp, 4),
                    "control_mean": round(mn, 4),
                    "control_std": round(sn, 4),
                    "cohen_d": round(d_val, 3),
                    "abs_auc": round(auc_best, 4),
                    "direction": "Design > Control" if d_val >= 0 else "Control > Design",
                    "perm_p": round(p_val, 4),
                }
            )
    stats.sort(key=lambda r: abs(r["cohen_d"]), reverse=True)
    return stats


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise SystemExit(f"Missing {MANIFEST_PATH}; run fetch_design_corpus.py first")
    for req_bin in (INFO_BIN, DESIGN_CLI, DESIGN_METAL, SHADER_PATH):
        if not req_bin.is_file():
            raise SystemExit(f"Missing required artifact: {req_bin}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    items = manifest["items"]

    t0 = time.time()
    all_entries = []
    for it in items:
        all_entries.append(
            {
                "id": it["id"],
                "label": int(it["label"]),
                "pillar": it["pillar"],
                "group": it["group"],
                "source": it["source"],
                "title": it["title"],
                "artist": it["artist"],
                "category": it["category"],
                "rgb": CORPUS_DIR / "rgb24" / f"{it['id']}.rgb24",
                "rgba": CORPUS_DIR / "rgba8" / f"{it['id']}.rgba8",
            }
        )

    with tempfile.TemporaryDirectory(prefix="design_study_") as td:
        tmpdir = pathlib.Path(td)

        # 1. Batch Metal 3 BLOOM extraction across all 96 images
        batch_txt = tmpdir / "metal_batch.txt"
        batch_txt.write_text(
            "\n".join(f"{e['id']} {e['rgba']}" for e in all_entries) + "\n", encoding="utf-8"
        )
        metal_json = tmpdir / "metal_out.json"
        subprocess.run(
            [
                str(DESIGN_METAL),
                "--shader",
                str(SHADER_PATH),
                "--batch",
                str(batch_txt),
                "--out-json",
                str(metal_json),
            ],
            check=True,
        )
        metal_data = json.loads(metal_json.read_text(encoding="utf-8"))
        metal_by_id = {row["id"]: row for row in metal_data["results"]}

        # 2. INFO Algorithmic MDL + Ring-0 extraction per image
        main_records: List[Dict[str, object]] = []
        craft_records: List[Dict[str, object]] = []
        for idx, e in enumerate(all_entries, 1):
            info_feats = extract_info_features(e["rgb"], tmpdir)
            m = metal_by_id[e["id"]]
            row: Dict[str, object] = {
                "id": e["id"],
                "label": e["label"],
                "pillar": e["pillar"],
                "group": e["group"],
                "source": e["source"],
                "title": e["title"],
                "artist": e["artist"],
                "category": e["category"],
                **info_feats,
                "bloom_bilateral_sym": float(m["bilateral_sym"]),
                "bloom_ortho_align": float(m["ortho_align"]),
                "bloom_grad_coherence": float(m["grad_coherence"]),
                "bloom_prop_balance": float(m["prop_balance"]),
                "bloom_neg_space_ratio": float(m["neg_space_ratio"]),
                "bloom_edge_gini": float(m["edge_gini"]),
                "bloom_focus_ratio": float(m["focus_ratio"]),
                "bloom_palette_entropy": float(m["palette_entropy"]),
                "bloom_tonal_span": float(m["tonal_span"]),
                "bloom_mean_sat": float(m["mean_sat"]),
                "bloom_mean_lum": float(m["mean_lum"]),
                "bloom_gpu_ms": float(m["gpu_ms"]),
            }
            if e["label"] >= 0:
                main_records.append(row)
            else:
                craft_records.append(row)
            if idx % 16 == 0 or idx == len(all_entries):
                print(f"  Extracted INFO+BLOOM {idx}/{len(all_entries)}...")

    design_rows = [r for r in main_records if r["label"] == 1]
    control_rows = [r for r in main_records if r["label"] == 0]

    # 3. Feature statistics (Design n=40 vs Control n=40)
    feature_stats = compute_feature_stats(design_rows, control_rows, n_perm=2000)

    top3_info = [s["feature"] for s in feature_stats if s["engine"] == "INFO"][:3]
    top3_bloom = [s["feature"] for s in feature_stats if s["engine"] == "BLOOM"][:3]

    # 4. Ablation CV (LOOCV + Stratified 5-Fold)
    ablation = {
        "INFO_all": eval_loocv_and_5fold(main_records, INFO_FEATURES),
        "BLOOM_all": eval_loocv_and_5fold(main_records, BLOOM_FEATURES),
        "FUSION_all": eval_loocv_and_5fold(main_records, INFO_FEATURES + BLOOM_FEATURES),
        "INFO_top3": eval_loocv_and_5fold(main_records, top3_info),
        "BLOOM_top3": eval_loocv_and_5fold(main_records, top3_bloom),
        "FUSION_top3": eval_loocv_and_5fold(main_records, top3_info + top3_bloom),
    }

    for i, rec in enumerate(main_records):
        rec["loocv_info_prob"] = ablation["INFO_all"]["loocv_probs"][i]
        rec["loocv_bloom_prob"] = ablation["BLOOM_all"]["loocv_probs"][i]
        rec["loocv_fusion_prob"] = ablation["FUSION_all"]["loocv_probs"][i]
        rec["loocv_fusion_top3_prob"] = ablation["FUSION_top3"]["loocv_probs"][i]

    # 5. Per-pillar accuracy & feature profiles (architecture, fashion, spatial, landscape)
    pillar_profiles: Dict[str, object] = {}
    all_21 = INFO_FEATURES + BLOOM_FEATURES
    for pillar in PILLARS:
        p_indices = [i for i, r in enumerate(main_records) if r["pillar"] == pillar]
        p_rows = [main_records[i] for i in p_indices]
        p_stats = compute_feature_stats(p_rows, control_rows, n_perm=2000)
        pillar_profiles[pillar] = {
            "count": len(p_rows),
            "loocv_acc_info": round(sum(1 for r in p_rows if r["loocv_info_prob"] >= 0.5) / len(p_rows), 4),
            "loocv_acc_bloom": round(sum(1 for r in p_rows if r["loocv_bloom_prob"] >= 0.5) / len(p_rows), 4),
            "loocv_acc_fusion": round(sum(1 for r in p_rows if r["loocv_fusion_prob"] >= 0.5) / len(p_rows), 4),
            "loocv_acc_fusion_top3": round(sum(1 for r in p_rows if r["loocv_fusion_top3_prob"] >= 0.5) / len(p_rows), 4),
            "cv5_acc_fusion": round(
                sum(1 for i in p_indices if ablation["FUSION_all"]["cv5_probs"][i] >= 0.5) / len(p_indices), 4
            ),
            "mean_fusion_prob": round(sum(float(r["loocv_fusion_prob"]) for r in p_rows) / len(p_rows), 4),
            "feature_means": {
                f: round(sum(float(r[f]) for r in p_rows) / len(p_rows), 4) for f in all_21
            },
            "top_separators_vs_control": p_stats[:6],
        }

    control_means = {
        f: round(sum(float(r[f]) for r in control_rows) / len(control_rows), 4) for f in all_21
    }

    # 6. Zero-Shot Generalization on 16 Ceramic & Industrial Craft Holdouts
    train_y = [int(r["label"]) for r in main_records]
    model_defs = {
        "INFO_all": INFO_FEATURES,
        "BLOOM_all": BLOOM_FEATURES,
        "FUSION_all": INFO_FEATURES + BLOOM_FEATURES,
        "INFO_top3": top3_info,
        "BLOOM_top3": top3_bloom,
        "FUSION_top3": top3_info + top3_bloom,
    }
    zeroshot_summary: Dict[str, object] = {}
    craft_preds_by_model: Dict[str, List[float]] = {}
    for mname, feats in model_defs.items():
        tr_x = [[float(r[f]) for f in feats] for r in main_records]
        craft_x = [[float(r[f]) for f in feats] for r in craft_records]
        ctrl_x = [[float(r[f]) for f in feats] for r in control_rows]
        c_probs = fit_predict_logistic(tr_x, train_y, craft_x)
        # Out-of-sample control baseline using LOOCV probs from main corpus for fair Craft vs Control AUC
        ctrl_loo_probs = [
            ablation[mname]["loocv_probs"][i]
            for i, r in enumerate(main_records)
            if r["label"] == 0
        ]
        craft_preds_by_model[mname] = c_probs
        auc_vs_ctrl = roc_auc(c_probs + ctrl_loo_probs, [1] * len(c_probs) + [0] * len(ctrl_loo_probs))
        pos_rate = sum(1 for p in c_probs if p >= 0.5) / float(len(c_probs))
        cer_probs = [p for p, r in zip(c_probs, craft_records) if r["pillar"] == "ceramic_craft"]
        ind_probs = [p for p, r in zip(c_probs, craft_records) if r["pillar"] == "industrial_craft"]
        zeroshot_summary[mname] = {
            "craft_positive_rate": round(pos_rate, 4),
            "craft_hits": sum(1 for p in c_probs if p >= 0.5),
            "craft_total": len(c_probs),
            "mean_prob": round(sum(c_probs) / len(c_probs), 4),
            "ceramic_positive_rate": round(sum(1 for p in cer_probs if p >= 0.5) / len(cer_probs), 4),
            "industrial_positive_rate": round(sum(1 for p in ind_probs if p >= 0.5) / len(ind_probs), 4),
            "craft_vs_control_auc": round(auc_vs_ctrl, 4),
        }

    for idx, r in enumerate(craft_records):
        r["zeroshot_info_prob"] = round(craft_preds_by_model["INFO_all"][idx], 4)
        r["zeroshot_bloom_prob"] = round(craft_preds_by_model["BLOOM_all"][idx], 4)
        r["zeroshot_fusion_prob"] = round(craft_preds_by_model["FUSION_all"][idx], 4)
        r["zeroshot_fusion_top3_prob"] = round(craft_preds_by_model["FUSION_top3"][idx], 4)

    craft_stats = compute_feature_stats(craft_records, control_rows, n_perm=2000)

    elapsed = round(time.time() - t0, 2)
    out_obj = {
        "metal_device": metal_data.get("device", "Apple GPU"),
        "metal_total_gpu_ms": round(float(metal_data.get("total_gpu_ms", 0.0)), 4),
        "elapsed_sec": elapsed,
        "sample_counts": {
            "design": len(design_rows),
            "control": len(control_rows),
            "zeroshot_craft": len(craft_records),
            "pillars": {p: sum(1 for r in design_rows if r["pillar"] == p) for p in PILLARS},
            "ceramic_craft": sum(1 for r in craft_records if r["pillar"] == "ceramic_craft"),
            "industrial_craft": sum(1 for r in craft_records if r["pillar"] == "industrial_craft"),
        },
        "top3_features": {"INFO": top3_info, "BLOOM": top3_bloom},
        "feature_stats": feature_stats,
        "ablation": ablation,
        "pillar_profiles": pillar_profiles,
        "control_feature_means": control_means,
        "zeroshot_craft": {
            "summary": zeroshot_summary,
            "top_separators_vs_control": craft_stats[:8],
            "items": craft_records,
        },
        "items": main_records,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n=== DESIGN Empirical Study (n={len(main_records)} [40 Design + 40 Control] + {len(craft_records)} Zero-Shot Craft, "
        f"Metal={out_obj['metal_device']} {out_obj['metal_total_gpu_ms']:.2f}ms, {elapsed}s) ==="
    )
    print(f"{'Model':<14} {'#Feat':>5} {'LOOCV Acc':>10} {'LOOCV AUC':>10} {'5-Fold Acc':>11} {'5-Fold AUC':>11}")
    print("-" * 68)
    for k, v in ablation.items():
        print(
            f"{k:<14} {len(v['features']):>5} {v['loocv_acc']*100:>9.1f}% {v['loocv_auc']:>10.4f} "
            f"{v['cv5_acc']*100:>10.1f}% {v['cv5_auc']:>11.4f}"
        )

    print("\nTop Feature Separators (Design n=40 vs Control n=40):")
    print(f"{'Engine':<7} {'Feature':<22} {'Design':>14} {'Control':>14} {'d':>7} {'AUC':>7} {'p':>7}")
    print("-" * 82)
    for s in feature_stats[:12]:
        print(
            f"{s['engine']:<7} {s['feature']:<22} "
            f"{s['design_mean']:>6.3f}±{s['design_std']:<5.3f} "
            f"{s['control_mean']:>6.3f}±{s['control_std']:<5.3f} "
            f"{s['cohen_d']:>+7.3f} {s['abs_auc']:>7.4f} {s['perm_p']:>7.4f}"
        )

    print("\n4-Pillar LOOCV Accuracy:")
    for p in PILLARS:
        pr = pillar_profiles[p]
        print(
            f"  {p:<12} INFO={pr['loocv_acc_info']*100:5.1f}% | BLOOM={pr['loocv_acc_bloom']*100:5.1f}% | "
            f"FUSION={pr['loocv_acc_fusion']*100:5.1f}% (mean p={pr['mean_fusion_prob']:.3f})"
        )

    print("\nZero-Shot Craft Holdouts (n=16: 8 Ceramic + 8 Industrial):")
    for mname, zs in zeroshot_summary.items():
        print(
            f"  {mname:<14} hits={zs['craft_hits']}/{zs['craft_total']} ({zs['craft_positive_rate']*100:5.1f}%), "
            f"AUC_vs_ctrl={zs['craft_vs_control_auc']:.4f}, mean_p={zs['mean_prob']:.3f}"
        )


if __name__ == "__main__":
    main()
