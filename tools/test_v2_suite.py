#!/usr/bin/env python3
"""DESIGN v2.0 End-to-End Verification & Evaluation Suite.

Verifies:
1. Batch Metal 3 GPU `--maps` parity against cached 96-image corpus (`build/corpus/rgba8/`)
   and strict in-fold LOOCV + Stratified 5-Fold CV pillar-conditioned recall vs v1.0 global hyperplane
   + Zero-Shot Craft preservation (`n=16`).
2. Controlled A/B `diff` (real cluttered control vs clean cropped/calm edit -> strict friction decrease & IMPROVED).
3. `compat` verification (calm tonal match HARMONIOUS vs busy multi-texture PATTERN_CLASH).
4. `rank` batch ranking + `lint` deterministic exit codes (0 PASS vs 2 FAIL) + JPG/PNG normalization.
5. Live ephemeral HTTP `studio` server round-trip (GET /api/profiles, GET /api/study, POST /api/{critique,diff,compat,lint}).

Writes measured report to build/design_v2_eval.json and exits 0 iff all checks pass.
"""

from __future__ import annotations

import base64
import json
import math
import pathlib
import random
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import design_tool  # noqa: E402

STUDY_PATH = ROOT / "build" / "design_study_results.json"
CORPUS_RGBA = ROOT / "build" / "corpus" / "rgba8"
CORPUS_RGB = ROOT / "build" / "corpus" / "rgb24"
EVAL_OUT = ROOT / "build" / "design_v2_eval.json"

TRAIN_PILLARS = ["architecture", "fashion", "spatial", "landscape"]


def cohen_d(pv, nv):
    mp = sum(pv) / len(pv)
    mn = sum(nv) / len(nv)
    vp = sum((x - mp) ** 2 for x in pv) / max(1, len(pv) - 1)
    vn = sum((x - mn) ** 2 for x in nv) / max(1, len(nv) - 1)
    pooled = math.sqrt(((len(pv) - 1) * vp + (len(nv) - 1) * vn) / max(1, len(pv) + len(nv) - 2))
    return (mp - mn) / pooled if pooled > 1e-12 else 0.0


def roc_auc(scores, labels):
    pairs = sorted(zip(scores, labels), key=lambda kv: kv[0])
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def solve_linear(A, b):
    n = len(b)
    M = [row[:] + [bi] for row, bi in zip(A, b)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col] if abs(M[col][col]) > 1e-12 else 1e-12
        for j in range(col, n + 1):
            M[col][j] /= div
        for r in range(n):
            if r != col and abs(M[r][col]) > 1e-12:
                fac = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_ridge(tr_rows, tr_y, sw, feats, lam):
    n = len(tr_rows)
    dim = len(feats)
    means = [sum(float(r[f]) for r in tr_rows) / n for f in feats]
    stds = [
        max(1e-6, math.sqrt(sum((float(r[f]) - means[j]) ** 2 for r in tr_rows) / n))
        for j, f in enumerate(feats)
    ]
    tx = [[(float(r[f]) - means[j]) / stds[j] for j, f in enumerate(feats)] + [1.0] for r in tr_rows]
    m = dim + 1
    A = [[0.0] * m for _ in range(m)]
    b = [0.0] * m
    for row, y, w in zip(tx, tr_y, sw):
        t = 1.0 if y == 1 else -1.0
        for j in range(m):
            b[j] += w * row[j] * t
            for k in range(j, m):
                A[j][k] += w * row[j] * row[k]
    for j in range(m):
        for k in range(j):
            A[j][k] = A[k][j]
        A[j][j] += (lam if j < dim else 1e-4)
    return means, stds, solve_linear(A, b)


def pred_ridge_prob(model, row, feats):
    means, stds, coef = model
    z = sum(c * ((float(row[f]) - m) / s) for c, f, m, s in zip(coef[:-1], feats, means, stds)) + coef[-1]
    return design_tool.sigmoid(2.0 * z)


def train_and_predict_v2_fold(tr_rows, te_rows, feats, hp):
    k_top = int(hp["k_top"])
    ap = float(hp["alpha_pillar"])
    ar = float(hp["alpha_rbf"])
    ag = float(hp["alpha_global"])
    gamma = float(hp["gamma"])
    lam_pil = float(hp["lam_pil"])
    lam_glob = float(hp["lam_glob"])

    tr_y_all = [int(r["label"]) for r in tr_rows]
    m_glob = fit_ridge(tr_rows, tr_y_all, [1.0] * len(tr_rows), feats, lam=lam_glob)
    tr_neg = [r for r in tr_rows if int(r["label"]) == 0]
    des = [r for r in tr_rows if int(r["label"]) == 1]

    d_means = {f: sum(float(r[f]) for r in tr_rows) / len(tr_rows) for f in feats}
    d_stds = {
        f: max(1e-6, math.sqrt(sum((float(r[f]) - d_means[f]) ** 2 for r in tr_rows) / len(tr_rows)))
        for f in feats
    }

    p_centroids = {}
    experts = {}
    for p in TRAIN_PILLARS:
        tr_p = [r for r in des if r["pillar"] == p]
        p_centroids[p] = {f: sum(float(r[f]) for r in tr_p) / len(tr_p) for f in feats}
        ranked = sorted(
            feats,
            key=lambda f: abs(cohen_d([float(r[f]) for r in tr_p], [float(r[f]) for r in tr_neg])),
            reverse=True,
        )
        sel = ranked[:k_top]
        sub = tr_p + tr_neg
        sub_y = [1] * len(tr_p) + [0] * len(tr_neg)
        w_p = float(len(tr_neg)) / max(1, len(tr_p))
        sw = [w_p] * len(tr_p) + [1.0] * len(tr_neg)
        m_pil = fit_ridge(sub, sub_y, sw, sel, lam=lam_pil)
        s_means = {f: sum(float(r[f]) for r in sub) / len(sub) for f in sel}
        s_stds = {
            f: max(1e-6, math.sqrt(sum((float(r[f]) - s_means[f]) ** 2 for r in sub) / len(sub)))
            for f in sel
        }
        experts[p] = (sel, m_pil, tr_p, tr_neg, s_means, s_stds)

    out = []
    for row in te_rows:
        p_use = min(
            TRAIN_PILLARS,
            key=lambda p: sum(((float(row[f]) - p_centroids[p][f]) / d_stds[f]) ** 2 for f in feats),
        )
        p_glob = pred_ridge_prob(m_glob, row, feats)
        sel, m_pil, tr_p, tr_neg, s_means, s_stds = experts[p_use]
        p_pil = pred_ridge_prob(m_pil, row, sel)
        kp = sum(
            math.exp(-gamma * sum(((float(row[f]) - float(r[f])) / s_stds[f]) ** 2 for f in sel) / len(sel))
            for r in tr_p
        ) / max(1, len(tr_p))
        kn = sum(
            math.exp(-gamma * sum(((float(row[f]) - float(r[f])) / s_stds[f]) ** 2 for f in sel) / len(sel))
            for r in tr_neg
        ) / max(1, len(tr_neg))
        p_rbf = kp / (kp + kn + 1e-12)
        out.append((ap * p_pil + ar * p_rbf + ag * p_glob, p_use))
    return out


def verify_corpus_gpu_maps_and_cv(study: dict, profiles: dict) -> dict:
    print("[1/5] Verifying 96-image cached Metal 3 --maps batch + strict v2.0 pillar CV...")
    items = study["items"]
    craft = study["zeroshot_craft"]["items"]
    all_96 = items + craft

    # Verify all 96 cached rgb24/rgba8 files exist & run batch Metal 3 --maps across all 96
    with tempfile.TemporaryDirectory(prefix="v2_batch96_") as td:
        tdir = pathlib.Path(td)
        manifest = tdir / "batch96.txt"
        lines = []
        for r in all_96:
            rgb_p = CORPUS_RGB / f"{r['id']}.rgb24"
            rgba_p = CORPUS_RGBA / f"{r['id']}.rgba8"
            assert rgb_p.is_file() and rgb_p.stat().st_size == 196608, f"Missing {rgb_p}"
            assert rgba_p.is_file() and rgba_p.stat().st_size == 262144, f"Missing {rgba_p}"
            lines.append(f"{r['id']} {rgba_p}")
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out_json = tdir / "metal96_maps.json"
        subprocess.run(
            [
                str(design_tool.DESIGN_METAL),
                "--shader", str(design_tool.SHADER_PATH),
                "--batch", str(manifest),
                "--maps",
                "--out-json", str(out_json),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        mdata = json.loads(out_json.read_text(encoding="utf-8"))
        assert len(mdata["results"]) == 96
        max_delta = 0.0
        by_id = {x["id"]: x for x in mdata["results"]}
        for r in all_96:
            mr = by_id[r["id"]]
            for k in ("tile_energy", "tile_sym_err", "tile_lum", "tile_sat"):
                assert len(mr[k]) == 64, f"Expected 64 elements for {k}"
            assert len(mr["palette_hist"]) == 12 and sum(mr["palette_hist"]) == 4096
            assert len(mr["quadrant_mass"]) == 4
            max_delta = max(max_delta, abs(float(mr["bilateral_sym"]) - float(r["bloom_bilateral_sym"])))
        assert max_delta < 1e-4, f"Metal --maps parity drift: {max_delta}"

    # Strict in-fold LOOCV & Stratified 5-Fold CV (zero leakage)
    feats = profiles["features"]
    hp = profiles["model_hyperparams"]
    Y = [int(r["label"]) for r in items]

    loo_probs = []
    for i in range(len(items)):
        tr = [items[k] for k in range(len(items)) if k != i]
        pr, _ = train_and_predict_v2_fold(tr, [items[i]], feats, hp)[0]
        loo_probs.append(pr)

    rng = random.Random(20261201)
    folds = [[] for _ in range(5)]
    groups = {}
    for idx, r in enumerate(items):
        groups.setdefault(r["pillar"], []).append(idx)
    for _, idxs in sorted(groups.items()):
        sh = list(idxs)
        rng.shuffle(sh)
        for pos, idx in enumerate(sh):
            folds[pos % 5].append(idx)

    kf_probs = [0.0] * len(items)
    for f_i in range(5):
        ts = set(folds[f_i])
        tr = [items[k] for k in range(len(items)) if k not in ts]
        te = [items[k] for k in folds[f_i]]
        preds = train_and_predict_v2_fold(tr, te, feats, hp)
        for k, (pr, _) in zip(folds[f_i], preds):
            kf_probs[k] = pr

    craft_preds = [pr for pr, _ in train_and_predict_v2_fold(items, craft, feats, hp)]
    ctrl_loo = [loo_probs[i] for i, r in enumerate(items) if int(r["label"]) == 0]
    craft_auc = roc_auc(craft_preds + ctrl_loo, [1] * len(craft_preds) + [0] * len(ctrl_loo))
    cer_preds = [p for p, r in zip(craft_preds, craft) if r["pillar"] == "ceramic_craft"]
    ind_preds = [p for p, r in zip(craft_preds, craft) if r["pillar"] == "industrial_craft"]

    v1_ab = study["ablation"]["FUSION_all"]
    v1_pillars = study["pillar_profiles"]
    v2_loo_acc = sum(1 for p, y in zip(loo_probs, Y) if (1 if p >= 0.5 else 0) == y) / float(len(Y))
    v2_loo_auc = roc_auc(loo_probs, Y)
    v2_cv5_acc = sum(1 for p, y in zip(kf_probs, Y) if (1 if p >= 0.5 else 0) == y) / float(len(Y))
    v2_cv5_auc = roc_auc(kf_probs, Y)

    pillar_comparison = {}
    v2_recalls_loo = []
    v2_recalls_5f = []
    v1_recalls_loo = []
    for p in TRAIN_PILLARS:
        idxs = [i for i, r in enumerate(items) if r["pillar"] == p]
        rec_loo = sum(1 for i in idxs if loo_probs[i] >= 0.5) / float(len(idxs))
        rec_5f = sum(1 for i in idxs if kf_probs[i] >= 0.5) / float(len(idxs))
        v1_rec = float(v1_pillars[p]["loocv_acc_fusion"])
        v2_recalls_loo.append(rec_loo)
        v2_recalls_5f.append(rec_5f)
        v1_recalls_loo.append(v1_rec)
        pillar_comparison[p] = {
            "v1_fusion_all_loocv_recall": round(v1_rec, 4),
            "v1_fusion_top3_loocv_recall": round(float(v1_pillars[p]["loocv_acc_fusion_top3"]), 4),
            "v2_pillar_loocv_recall": round(rec_loo, 4),
            "v2_pillar_cv5_recall": round(rec_5f, 4),
            "delta_vs_v1_fusion_all": round(rec_loo - v1_rec, 4),
        }
        assert rec_loo > v1_rec, f"Expected v2 recall > v1 on {p}: {rec_loo} vs {v1_rec}"

    v1_mean_recall = sum(v1_recalls_loo) / 4.0
    v2_mean_recall_loo = sum(v2_recalls_loo) / 4.0
    v2_mean_recall_5f = sum(v2_recalls_5f) / 4.0
    craft_hits = sum(1 for p in craft_preds if p >= 0.5)

    assert v2_loo_acc > float(v1_ab["loocv_acc"]), f"v2 LOOCV {v2_loo_acc} <= v1 {v1_ab['loocv_acc']}"
    assert v2_mean_recall_loo > v1_mean_recall
    assert craft_hits >= 14, f"Expected >= 14/16 craft hits, got {craft_hits}"

    print(
        f"  -> 96-image batch GPU maps: {mdata['total_gpu_ms']:.2f} ms (max_drift={max_delta:.2e}), "
        f"v2 LOOCV={v2_loo_acc*100:.1f}% (AUC={v2_loo_auc:.4f}) vs v1={v1_ab['loocv_acc']*100:.1f}%, "
        f"4-Pillar Mean Recall={v2_mean_recall_loo*100:.1f}% vs v1={v1_mean_recall*100:.1f}%, "
        f"Craft={craft_hits}/16 (AUC={craft_auc:.4f})"
    )
    return {
        "batch_96_gpu_ms": round(float(mdata["total_gpu_ms"]), 4),
        "metal_device": mdata.get("device", "Apple GPU"),
        "maps_parity_max_delta": round(max_delta, 8),
        "v1_global_fusion_all": {
            "loocv_acc": v1_ab["loocv_acc"],
            "loocv_auc": v1_ab["loocv_auc"],
            "cv5_acc": v1_ab["cv5_acc"],
            "cv5_auc": v1_ab["cv5_auc"],
            "mean_4pillar_recall_loocv": round(v1_mean_recall, 4),
        },
        "v2_pillar_conditioned": {
            "loocv_acc": round(v2_loo_acc, 4),
            "loocv_auc": round(v2_loo_auc, 4),
            "cv5_acc": round(v2_cv5_acc, 4),
            "cv5_auc": round(v2_cv5_auc, 4),
            "mean_4pillar_recall_loocv": round(v2_mean_recall_loo, 4),
            "mean_4pillar_recall_cv5": round(v2_mean_recall_5f, 4),
            "ctrl_specificity_loocv": round(sum(1 for p in ctrl_loo if p < 0.5) / float(len(ctrl_loo)), 4),
        },
        "per_pillar": pillar_comparison,
        "zeroshot_craft": {
            "hits": craft_hits,
            "total": len(craft_preds),
            "positive_rate": round(craft_hits / float(len(craft_preds)), 4),
            "ceramic_rate": round(sum(1 for p in cer_preds if p >= 0.5) / float(len(cer_preds)), 4),
            "industrial_rate": round(sum(1 for p in ind_preds if p >= 0.5) / float(len(ind_preds)), 4),
            "craft_vs_control_auc": round(craft_auc, 4),
        },
    }


def _run_cli_json(args_list, expected_rc=0):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "design_tool.py")] + args_list,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == expected_rc, f"CLI {args_list} returned {proc.returncode} != {expected_rc}: {proc.stderr}"
    return json.loads(proc.stdout)


def verify_controlled_diff(tmpdir: pathlib.Path) -> dict:
    print("[2/5] Verifying controlled A/B diff (cluttered control vs clean calm edit)...")
    before_rgba = CORPUS_RGBA / "ctrl_01.rgba8"
    before_png = tmpdir / "ctrl_01_before.png"
    after_png = tmpdir / "ctrl_01_clean_after.png"

    # Convert ctrl_01.rgba8 -> PNG (Before)
    subprocess.run(
        [
            design_tool.FFMPEG_BIN, "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "256x256", "-i", str(before_rgba),
            str(before_png),
        ],
        check=True,
    )
    # Create clean calm revision: centered focus crop + subtle calm framing margin + mild blur/tone softening
    subprocess.run(
        [
            design_tool.FFMPEG_BIN, "-loglevel", "error", "-y",
            "-i", str(before_png),
            "-vf", "crop=160:160:48:48,scale=192:192:flags=lanczos,gblur=sigma=1.6,pad=256:256:32:32:color=#d8dce2",
            str(after_png),
        ],
        check=True,
    )
    res = _run_cli_json(["diff", str(before_png), str(after_png), "--json"])
    assert res["verdict"] == "IMPROVED", f"Expected IMPROVED, got {res['verdict']}"
    assert res["delta_friction"] < 0.0, f"Expected delta_friction < 0, got {res['delta_friction']}"
    assert res["delta_score"] > 0.0, f"Expected delta_score > 0, got {res['delta_score']}"
    assert len(res["delta_tile_friction"]) == 64
    assert len(res["deltas"]) == 22  # 21 features + bloom_mean_lum
    print(
        f"  -> diff verdict={res['verdict']}, score {res['before_score']}->{res['after_score']} ({res['delta_score']:+.2f}), "
        f"friction {res['before_friction']}->{res['after_friction']} ({res['delta_friction']:+.4f}), "
        f"improved_tiles={res['improved_tiles']}/64"
    )
    return {
        "before_image": "ctrl_01_before.png",
        "after_image": "ctrl_01_clean_after.png",
        "verdict": res["verdict"],
        "before_score": res["before_score"],
        "after_score": res["after_score"],
        "delta_score": res["delta_score"],
        "before_friction": res["before_friction"],
        "after_friction": res["after_friction"],
        "delta_friction": res["delta_friction"],
        "improved_tiles": res["improved_tiles"],
        "regressed_tiles": res["regressed_tiles"],
    }


def verify_compat(tmpdir: pathlib.Path) -> dict:
    print("[3/5] Verifying compat (calm tonal match vs busy multi-texture clash)...")
    # Calm context + calm tonal match (synthetic/real): fashion_01 + craft_b_02 (HARMONIOUS) vs fashion_01 + ctrl_10 (PATTERN_CLASH)
    ctx = CORPUS_RGBA / "fashion_01.rgba8"
    calm = CORPUS_RGBA / "craft_b_02.rgba8"
    clash = CORPUS_RGBA / "ctrl_10.rgba8"

    res = _run_cli_json(["compat", str(ctx), str(calm), str(clash), "--json"])
    r_calm, r_clash = res["results"]
    assert r_calm["verdict"] == "HARMONIOUS", f"Expected HARMONIOUS for calm match, got {r_calm}"
    assert r_clash["verdict"] == "PATTERN_CLASH", f"Expected PATTERN_CLASH for busy clutter, got {r_clash}"
    assert r_calm["compat_score"] > r_clash["compat_score"]
    assert r_calm["clash_index"] < r_clash["clash_index"]
    print(
        f"  -> calm={r_calm['verdict']} ({r_calm['compat_score']:.1f}, NCD={r_calm['ncd']:.4f}, ΔH={r_calm['delta_palette_entropy']:+.3f}) | "
        f"clash={r_clash['verdict']} ({r_clash['compat_score']:.1f}, NCD={r_clash['ncd']:.4f}, ΔH={r_clash['delta_palette_entropy']:+.3f})"
    )
    return {"harmonious": r_calm, "pattern_clash": r_clash}


def verify_rank_lint_and_formats(tmpdir: pathlib.Path) -> dict:
    print("[4/5] Verifying rank, lint exit codes (0 vs 2), and JPG/PNG normalization...")
    # JPG & PNG round-trip via critique
    jpg_p = tmpdir / "fashion_01.jpg"
    png_p = tmpdir / "ctrl_01.png"
    subprocess.run(
        [
            design_tool.FFMPEG_BIN, "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "256x256", "-i", str(CORPUS_RGBA / "fashion_01.rgba8"),
            str(jpg_p),
        ],
        check=True,
    )
    subprocess.run(
        [
            design_tool.FFMPEG_BIN, "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "256x256", "-i", str(CORPUS_RGBA / "ctrl_01.rgba8"),
            str(png_p),
        ],
        check=True,
    )
    crit_jpg = _run_cli_json(["critique", str(jpg_p), "--pillar", "auto", "--style", "nordic-minimal", "--json"])
    assert len(crit_jpg["friction_map"]) == 64
    assert len(crit_jpg["palette"]) == 12
    assert len(crit_jpg["metrics"]) == 22

    # Rank batch
    rank_res = _run_cli_json([
        "rank",
        str(jpg_p),
        str(CORPUS_RGBA / "arch_04.rgba8"),
        str(png_p),
        str(CORPUS_RGBA / "ctrl_10.rgba8"),
        "--style", "nordic-minimal",
        "--top", "4",
        "--json",
    ])
    assert rank_res["returned"] == 4
    top1 = rank_res["rankings"][0]
    bot1 = rank_res["rankings"][-1]
    assert top1["filename"] in ("fashion_01.jpg", "arch_04.rgba8")
    assert bot1["filename"] in ("ctrl_01.png", "ctrl_10.rgba8")

    # Lint exit 0 vs exit 2
    lint_pass = _run_cli_json(["lint", str(CORPUS_RGBA / "fashion_01.rgba8"), "--style", "nordic-minimal", "--json"], expected_rc=0)
    lint_fail = _run_cli_json(["lint", str(CORPUS_RGBA / "ctrl_01.rgba8"), "--style", "nordic-minimal", "--json"], expected_rc=2)
    assert lint_pass["passed"] is True and lint_pass["exit_code"] == 0
    assert lint_fail["passed"] is False and lint_fail["exit_code"] == 2 and len(lint_fail["violations"]) >= 2

    print(
        f"  -> rank #1={top1['filename']} ({top1['score']:.1f}), #4={bot1['filename']} ({bot1['score']:.1f}) | "
        f"lint pass rc=0 ({lint_pass['passed_count']}/{lint_pass['total_count']}), "
        f"fail rc=2 ({lint_fail['passed_count']}/{lint_fail['total_count']})"
    )
    return {
        "jpg_critique_score": crit_jpg["score"],
        "rank_top1": top1["filename"],
        "rank_top1_score": top1["score"],
        "rank_bottom": bot1["filename"],
        "rank_bottom_score": bot1["score"],
        "lint_pass_exit_code": 0,
        "lint_pass_checks": f"{lint_pass['passed_count']}/{lint_pass['total_count']}",
        "lint_fail_exit_code": 2,
        "lint_fail_checks": f"{lint_fail['passed_count']}/{lint_fail['total_count']}",
        "lint_fail_violations": [v["feature"] for v in lint_fail["violations"]],
    }


def _http_json(url: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=25) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def verify_studio_http(tmpdir: pathlib.Path) -> dict:
    print("[5/5] Verifying live ephemeral HTTP studio server round-trip...")
    import os
    os.environ["DESIGN_STUDIO_QUIET"] = "1"
    srv = design_tool.create_studio_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Prepare PNG payloads
        f_png = tmpdir / "srv_fashion.png"
        c_png = tmpdir / "srv_ctrl.png"
        c_clean = tmpdir / "srv_ctrl_clean.png"
        craft_png = tmpdir / "srv_craft.png"
        for src_rgba, dst_png in [
            (CORPUS_RGBA / "fashion_01.rgba8", f_png),
            (CORPUS_RGBA / "ctrl_01.rgba8", c_png),
            (CORPUS_RGBA / "craft_b_02.rgba8", craft_png),
        ]:
            subprocess.run(
                [
                    design_tool.FFMPEG_BIN, "-loglevel", "error", "-y",
                    "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "256x256", "-i", str(src_rgba),
                    str(dst_png),
                ],
                check=True,
            )
        subprocess.run(
            [
                design_tool.FFMPEG_BIN, "-loglevel", "error", "-y",
                "-i", str(c_png),
                "-vf", "crop=160:160:48:48,scale=192:192:flags=lanczos,gblur=sigma=1.6,pad=256:256:32:32:color=#d8dce2",
                str(c_clean),
            ],
            check=True,
        )

        f_b64 = base64.b64encode(f_png.read_bytes()).decode("ascii")
        c_b64 = base64.b64encode(c_png.read_bytes()).decode("ascii")
        c_clean_b64 = base64.b64encode(c_clean.read_bytes()).decode("ascii")
        craft_b64 = base64.b64encode(craft_png.read_bytes()).decode("ascii")

        prof_res = _http_json(f"{base}/api/profiles")
        assert len(prof_res["pillars"]) == 5 and len(prof_res["styles"]) == 5

        study_res = _http_json(f"{base}/api/study")
        assert len(study_res["items"]) == 80 and len(study_res["zeroshot_craft"]["items"]) == 16

        crit_res = _http_json(f"{base}/api/critique", {
            "image_b64": f_b64,
            "filename": "fashion_01.png",
            "pillar": "auto",
            "style": "nordic-minimal",
        })
        assert crit_res["pillar"] == "fashion" and len(crit_res["friction_map"]) == 64

        diff_res = _http_json(f"{base}/api/diff", {
            "before_b64": c_b64,
            "after_b64": c_clean_b64,
            "pillar": "auto",
        })
        assert diff_res["verdict"] == "IMPROVED" and diff_res["delta_friction"] < 0.0

        compat_res = _http_json(f"{base}/api/compat", {
            "context_b64": f_b64,
            "candidate_b64": craft_b64,
        })
        assert compat_res["verdict"] == "HARMONIOUS"

        lint_res = _http_json(f"{base}/api/lint", {
            "image_b64": f_b64,
            "style": "nordic-minimal",
        })
        assert lint_res["passed"] is True and lint_res["exit_code"] == 0

        print("  -> All 6 HTTP endpoints (/api/profiles, /api/study, /api/critique, /api/diff, /api/compat, /api/lint) returned 200 OK")
        return {
            "endpoints_verified": [
                "GET /api/profiles",
                "GET /api/study",
                "POST /api/critique",
                "POST /api/diff",
                "POST /api/compat",
                "POST /api/lint",
            ],
            "critique_pillar": crit_res["pillar"],
            "critique_score": crit_res["score"],
            "diff_verdict": diff_res["verdict"],
            "compat_verdict": compat_res["verdict"],
            "lint_passed": lint_res["passed"],
        }
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> int:
    t0 = time.time()
    study = json.loads(STUDY_PATH.read_text(encoding="utf-8"))
    profiles = design_tool.load_profiles()

    cv_eval = verify_corpus_gpu_maps_and_cv(study, profiles)
    with tempfile.TemporaryDirectory(prefix="design_v2_suite_") as td:
        tdir = pathlib.Path(td)
        diff_eval = verify_controlled_diff(tdir)
        compat_eval = verify_compat(tdir)
        rank_lint_eval = verify_rank_lint_and_formats(tdir)
        studio_eval = verify_studio_http(tdir)

    report = {
        "schema_version": "design.v2.eval.v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "all_passed": True,
        "pillar_cv_comparison": cv_eval,
        "controlled_diff_test": diff_eval,
        "compat_test": compat_eval,
        "rank_and_lint_test": rank_lint_eval,
        "studio_http_roundtrip": studio_eval,
    }
    EVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    EVAL_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL DESIGN v2.0 TESTS PASSED in {report['elapsed_sec']}s -> wrote {EVAL_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
