#!/usr/bin/env python3
"""DESIGN v2.0 Engine — Pillar-Aware Critique, 8x8 Friction Heatmaps, A/B Diff,
Batch Rank, Material/Context Compatibility, Formal Style Linter, and Offline Studio Server.

Uses only Python stdlib + ffmpeg + ./build/design_cli + ../INFO/build/info
+ ./build/design_metal_vision (--shader shaders/design_bloom.metal --maps).
"""

from __future__ import annotations

import argparse
import base64
import binascii
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROFILES_PATH = ROOT / "tools" / "style_profiles.json"
STUDY_PATH = ROOT / "build" / "design_study_results.json"
INFO_BIN = pathlib.Path(os.environ.get("INFO_BIN", str(ROOT.parent / "INFO" / "build" / "info")))
DESIGN_CLI = ROOT / "build" / "design_cli"
DESIGN_METAL = ROOT / "build" / "design_metal_vision"
SHADER_PATH = ROOT / "shaders" / "design_bloom.metal"
FFMPEG_BIN = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"

RGB24_BYTES = 256 * 256 * 3
RGBA8_BYTES = 256 * 256 * 4

PALETTE_BINS = [
    {"bin": 0, "name": "Deep Neutral / Shadow", "hex": "#23272e"},
    {"bin": 1, "name": "Mid Neutral / Stone", "hex": "#7f8794"},
    {"bin": 2, "name": "Bright Neutral / Chalk", "hex": "#e2e6ec"},
    {"bin": 3, "name": "Red-Crimson", "hex": "#d94f4f"},
    {"bin": 4, "name": "Orange-Amber", "hex": "#e08438"},
    {"bin": 5, "name": "Yellow-Gold", "hex": "#dfb93d"},
    {"bin": 6, "name": "Chartreuse-Moss", "hex": "#92c444"},
    {"bin": 7, "name": "Emerald-Sage", "hex": "#3ea86b"},
    {"bin": 8, "name": "Teal-Cyan", "hex": "#33a3b5"},
    {"bin": 9, "name": "Azure-Cobalt", "hex": "#447be0"},
    {"bin": 10, "name": "Indigo-Violet", "hex": "#7e57d9"},
    {"bin": 11, "name": "Magenta-Rose", "hex": "#cc54a3"},
]

METRIC_LABELS = {
    "bloom_tonal_span": "Tonal Span",
    "bloom_neg_space_ratio": "Negative Space Ratio",
    "bloom_focus_ratio": "Edge Focus Ratio",
    "bloom_bilateral_sym": "Bilateral Symmetry",
    "bloom_edge_gini": "Edge Gini Concentration",
    "bloom_prop_balance": "Quadrant Mass Balance",
    "bloom_ortho_align": "Orthogonal Alignment",
    "bloom_grad_coherence": "Gradient Coherence",
    "bloom_palette_entropy": "Palette Entropy",
    "bloom_mean_sat": "Mean Saturation",
    "bloom_mean_lum": "Mean Luminance",
    "info_bpb_32": "INFO Entropy (32x32)",
    "info_bpb_64": "INFO Entropy (64x64)",
    "info_bpb_128": "INFO Entropy (128x128)",
    "info_bpb_256": "INFO Entropy (256x256)",
    "info_scale_gap": "Scale Compression Gap",
    "info_fg_bg_gap": "FG-BG Entropy Gap",
    "info_ncd_fg_bg": "FG-BG NCD",
    "info_mirror_ncd": "Bilateral Mirror NCD",
    "info_v_ncd": "Vertical Half NCD",
    "info_causal_v": "Vertical Causal MDL",
    "info_mirror_gap": "Mirror-vs-Vertical Gap",
}

_PROFILES_CACHE: Optional[Dict[str, Any]] = None


def load_profiles() -> Dict[str, Any]:
    global _PROFILES_CACHE
    if _PROFILES_CACHE is None:
        if not PROFILES_PATH.is_file():
            raise FileNotFoundError(f"Missing style profiles: {PROFILES_PATH}")
        _PROFILES_CACHE = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    return _PROFILES_CACHE


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def sigmoid(z: float) -> float:
    z = clamp(z, -20.0, 20.0)
    return 1.0 / (1.0 + math.exp(-z))


def check_binaries() -> None:
    for p in (DESIGN_CLI, DESIGN_METAL, SHADER_PATH, INFO_BIN):
        if not p.is_file():
            raise FileNotFoundError(f"Required binary or shader missing: {p}")
    if not pathlib.Path(FFMPEG_BIN).is_file():
        raise FileNotFoundError(f"ffmpeg not found at {FFMPEG_BIN}")


def normalize_image(src_path: pathlib.Path, rgb_out: pathlib.Path, rgba_out: pathlib.Path) -> None:
    """Normalize JPG/PNG/WebP or raw .rgb24/.rgba8 into 256x256 rgb24 + rgba8."""
    suffix = src_path.suffix.lower()
    raw_size = src_path.stat().st_size

    if suffix == ".rgb24" or (suffix not in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff") and raw_size == RGB24_BYTES):
        if raw_size != RGB24_BYTES:
            raise ValueError(f"Expected {RGB24_BYTES} bytes for .rgb24 input {src_path}, got {raw_size}")
        shutil.copyfile(src_path, rgb_out)
        subprocess.run(
            [
                FFMPEG_BIN, "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "256x256", "-i", str(rgb_out),
                "-pix_fmt", "rgba", "-f", "rawvideo", str(rgba_out),
            ],
            check=True,
        )
        return

    if suffix == ".rgba8" or (suffix not in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff") and raw_size == RGBA8_BYTES):
        if raw_size != RGBA8_BYTES:
            raise ValueError(f"Expected {RGBA8_BYTES} bytes for .rgba8 input {src_path}, got {raw_size}")
        shutil.copyfile(src_path, rgba_out)
        subprocess.run(
            [
                FFMPEG_BIN, "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "256x256", "-i", str(rgba_out),
                "-pix_fmt", "rgb24", "-f", "rawvideo", str(rgb_out),
            ],
            check=True,
        )
        return

    vf = "scale=256:256:force_original_aspect_ratio=increase:flags=lanczos,crop=256:256"
    subprocess.run(
        [
            FFMPEG_BIN, "-loglevel", "error", "-y", "-i", str(src_path),
            "-vf", vf, "-map_metadata", "-1",
            "-pix_fmt", "rgb24", "-f", "rawvideo", str(rgb_out),
        ],
        check=True,
    )
    subprocess.run(
        [
            FFMPEG_BIN, "-loglevel", "error", "-y", "-i", str(src_path),
            "-vf", vf, "-map_metadata", "-1",
            "-pix_fmt", "rgba", "-f", "rawvideo", str(rgba_out),
        ],
        check=True,
    )
    if rgb_out.stat().st_size != RGB24_BYTES or rgba_out.stat().st_size != RGBA8_BYTES:
        raise ValueError(f"Failed normalizing {src_path} to 256x256 raw pixel buffers")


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


def extract_info_for_rgb(rgb_path: pathlib.Path, workdir: pathlib.Path) -> Tuple[Dict[str, float], pathlib.Path]:
    sdir = workdir / "streams"
    sdir.mkdir(parents=True, exist_ok=True)
    cli_json = workdir / "cli.json"
    subprocess.run(
        [str(DESIGN_CLI), "extract", str(rgb_path), str(sdir), str(cli_json)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    b32 = info_eval_bpb(sdir / "hilbert_y32.bin", workdir / "y32.json")
    b64 = info_eval_bpb(sdir / "hilbert_y64.bin", workdir / "y64.json")
    b128 = info_eval_bpb(sdir / "hilbert_y128.bin", workdir / "y128.json")
    b256 = info_eval_bpb(sdir / "hilbert_y256.bin", workdir / "y256.json")
    bfg = info_eval_bpb(sdir / "center_fg.bin", workdir / "fg.json")
    bbg = info_eval_bpb(sdir / "surround_bg.bin", workdir / "bg.json")

    ncd_fg_bg = info_ncd(sdir / "center_fg.bin", sdir / "surround_bg.bin", workdir / "ncd_fgbg.json")
    mirror_ncd = info_ncd(sdir / "left_half.bin", sdir / "mirror_right_half.bin", workdir / "ncd_mir.json")
    v_ncd = info_ncd(sdir / "upper_half.bin", sdir / "lower_half.bin", workdir / "ncd_vert.json")
    causal_v = info_causal_mdl(sdir / "lower_half.bin", sdir / "upper_half.bin", workdir / "causal_v.json")

    feats = {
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
    }
    return feats, sdir


def extract_batch_features(
    image_paths: Sequence[pathlib.Path],
    tmpdir: pathlib.Path,
) -> List[Dict[str, Any]]:
    """Normalize all images and extract INFO + Metal 3 BLOOM + 8x8 maps in batch."""
    check_binaries()
    items = []
    manifest_lines = []
    for idx, src in enumerate(image_paths):
        item_dir = tmpdir / f"item_{idx}"
        item_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = item_dir / "img.rgb24"
        rgba_path = item_dir / "img.rgba8"
        normalize_image(src, rgb_path, rgba_path)
        item_id = f"item_{idx}"
        items.append((item_id, src, item_dir, rgb_path, rgba_path))
        manifest_lines.append(f"{item_id} {rgba_path}")

    metal_json = tmpdir / "metal_maps.json"
    if len(items) == 1:
        subprocess.run(
            [
                str(DESIGN_METAL),
                "--shader", str(SHADER_PATH),
                "--single", str(items[0][4]),
                "--maps",
                "--out-json", str(metal_json),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        batch_txt = tmpdir / "metal_batch.txt"
        batch_txt.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
        subprocess.run(
            [
                str(DESIGN_METAL),
                "--shader", str(SHADER_PATH),
                "--batch", str(batch_txt),
                "--maps",
                "--out-json", str(metal_json),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    metal_data = json.loads(metal_json.read_text(encoding="utf-8"))
    metal_results = metal_data["results"]
    metal_by_id = {row["id"]: row for row in metal_results}

    extracted: List[Dict[str, Any]] = []
    for idx, (item_id, src, item_dir, rgb_path, _rgba_path) in enumerate(items):
        info_feats, sdir = extract_info_for_rgb(rgb_path, item_dir)
        m = metal_results[0] if len(items) == 1 else metal_by_id[item_id]
        metrics = {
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
        }
        maps = {
            "tile_energy": [float(v) for v in m["tile_energy"]],
            "tile_sym_err": [float(v) for v in m["tile_sym_err"]],
            "tile_lum": [float(v) for v in m["tile_lum"]],
            "tile_sat": [float(v) for v in m["tile_sat"]],
            "palette_hist": [int(v) for v in m["palette_hist"]],
            "quadrant_mass": [float(v) for v in m["quadrant_mass"]],
            "gpu_ms": float(m["gpu_ms"]),
            "device": metal_data.get("device", "Apple GPU"),
        }
        extracted.append({
            "src": src,
            "metrics": metrics,
            "maps": maps,
            "streams_dir": sdir,
        })
    return extracted


def _pred_ridge(model: Dict[str, Any], metrics: Dict[str, float]) -> float:
    feats = model["features"]
    means = model["means"]
    stds = model["stds"]
    coef = model["coef"]
    z = sum(c * ((float(metrics[f]) - mu) / max(1e-6, sd)) for c, f, mu, sd in zip(coef[:-1], feats, means, stds)) + coef[-1]
    return sigmoid(2.0 * z)


def _pred_rbf(rbf_ref: Dict[str, Any], metrics: Dict[str, float], gamma: float) -> float:
    feats = rbf_ref["features"]
    means = rbf_ref["means"]
    stds = rbf_ref["stds"]
    x_norm = [(float(metrics[f]) - means[f]) / max(1e-6, stds[f]) for f in feats]
    d_dim = float(len(feats))

    def avg_k(vectors: List[List[float]]) -> float:
        tot = 0.0
        for vec in vectors:
            v_norm = [(v - means[f]) / max(1e-6, stds[f]) for v, f in zip(vec, feats)]
            d2 = sum((xn - vn) ** 2 for xn, vn in zip(x_norm, v_norm))
            tot += math.exp(-gamma * d2 / d_dim)
        return tot / max(1, len(vectors))

    kp = avg_k(rbf_ref["pos_vectors"])
    kn = avg_k(rbf_ref["neg_vectors"])
    return kp / (kp + kn + 1e-12)


def detect_best_pillar(metrics: Dict[str, float], profiles: Dict[str, Any]) -> Tuple[str, Dict[str, float]]:
    feats = profiles["features"]
    g_stds = profiles["global_feature_stds"]
    dists: Dict[str, float] = {}
    for p in profiles["train_pillars"]:
        centroid = profiles["pillars"][p]["centroid"]
        d2 = sum(((float(metrics[f]) - centroid[f]) / max(1e-6, g_stds[f])) ** 2 for f in feats)
        dists[p] = round(math.sqrt(d2 / len(feats)), 4)
    best_p = min(dists, key=lambda k: dists[k])
    return best_p, dists


def score_for_pillar(metrics: Dict[str, float], pillar: str, profiles: Dict[str, Any]) -> Dict[str, Any]:
    hp = profiles["model_hyperparams"]
    ap = float(hp["alpha_pillar"])
    ar = float(hp["alpha_rbf"])
    ag = float(hp["alpha_global"])
    gamma = float(hp["gamma"])

    p_glob = _pred_ridge(profiles["global_model"], metrics)
    pil_prof = profiles["pillars"][pillar]
    p_pil = _pred_ridge(pil_prof["ridge_model"], metrics)
    p_rbf = _pred_rbf(pil_prof["rbf_ref"], metrics, gamma=gamma)
    design_prob = clamp(ap * p_pil + ar * p_rbf + ag * p_glob, 0.0, 1.0)

    # Corridor fit score across top separators + core aesthetic anchors
    corridors = pil_prof["corridors"]
    key_feats = list(dict.fromkeys(pil_prof["selected_features"] + ["bloom_tonal_span", "bloom_neg_space_ratio", "info_bpb_128"]))
    fit_terms = []
    for f in key_feats:
        c = corridors[f]
        val = float(metrics[f])
        if c["min"] <= val <= c["max"]:
            fit_terms.append(1.0)
        else:
            dist = (c["min"] - val) if val < c["min"] else (val - c["max"])
            fit_terms.append(math.exp(-dist / max(1e-4, c["std"])))
    corridor_fit = 100.0 * (sum(fit_terms) / max(1, len(fit_terms)))

    return {
        "design_prob": round(design_prob, 4),
        "score": round(100.0 * design_prob, 2),
        "corridor_fit": round(corridor_fit, 2),
        "components": {
            "pillar_ridge": round(p_pil, 4),
            "pillar_rbf": round(p_rbf, 4),
            "global_ridge": round(p_glob, 4),
        },
    }


def _zone_name(row: int, col: int) -> str:
    v = "Top" if row <= 2 else ("Bottom" if row >= 5 else "Mid")
    h = "Left" if col <= 2 else ("Right" if col >= 5 else "Center")
    if v == "Mid" and h == "Center":
        return "Center"
    return f"{v}-{h}"


def compute_friction_map(
    metrics: Dict[str, float],
    maps: Dict[str, Any],
    pillar_profile: Dict[str, Any],
) -> Dict[str, Any]:
    corridors = pillar_profile["corridors"]
    t_energy = maps["tile_energy"]
    t_sym = maps["tile_sym_err"]
    t_lum = maps["tile_lum"]
    t_sat = maps["tile_sat"]

    target_sat_hi = float(corridors["bloom_mean_sat"]["max"])
    target_tonal_hi = float(corridors["bloom_tonal_span"]["max"])
    target_bpb_hi = float(corridors["info_bpb_128"]["max"])

    # Global pressure multiplier reflects excessive complexity or tonal glare beyond pillar corridor
    bpb_excess = max(0.0, float(metrics["info_bpb_128"]) - target_bpb_hi) / 2.5
    tonal_excess = max(0.0, float(metrics["bloom_tonal_span"]) - target_tonal_hi) / 0.35
    neg_deficit = max(0.0, float(corridors["bloom_neg_space_ratio"]["min"]) - float(metrics["bloom_neg_space_ratio"])) / 0.35
    pressure = clamp(1.0 + 0.18 * bpb_excess + 0.14 * tonal_excess + 0.14 * neg_deficit, 0.90, 1.35)

    friction_map: List[float] = []
    tile_reasons: List[Tuple[float, int, str]] = []
    mean_lum = float(metrics["bloom_mean_lum"])

    for t in range(64):
        e_term = clamp(t_energy[t] / 0.42)
        sym_term = clamp(t_sym[t] / 0.48)
        lum_dev = max(abs(t_lum[t] - mean_lum) * 1.35, max(0.0, t_lum[t] - 0.86) * 2.5 + max(0.0, 0.12 - t_lum[t]) * 2.5)
        lum_term = clamp(lum_dev)
        sat_term = clamp(max(0.0, t_sat[t] - min(0.45, target_sat_hi)) / 0.40)

        w_e = 0.42 * e_term
        w_s = 0.30 * sym_term
        w_l = 0.15 * lum_term
        w_c = 0.13 * sat_term
        f_val = clamp((w_e + w_s + w_l + w_c) * pressure, 0.0, 1.0)
        f_round = round(f_val, 4)
        friction_map.append(f_round)

        parts = [
            (w_e, "high visual edge clutter"),
            (w_s, "bilateral asymmetry"),
            (w_l, "tonal glare / shadow crush"),
            (w_c, "chromatic saturation spike"),
        ]
        dom_reason = max(parts, key=lambda kv: kv[0])[1]
        tile_reasons.append((f_round, t, dom_reason))

    tile_reasons.sort(key=lambda kv: kv[0], reverse=True)
    offending_zones = []
    for f_val, t, reason in tile_reasons[:4]:
        row, col = divmod(t, 8)
        offending_zones.append({
            "tile_idx": t,
            "row": row,
            "col": col,
            "zone": _zone_name(row, col),
            "friction": f_val,
            "tile_energy": round(t_energy[t], 4),
            "tile_sym_err": round(t_sym[t], 4),
            "reason": reason,
        })

    friction_grid = [friction_map[r * 8:(r + 1) * 8] for r in range(8)]
    mean_friction = round(sum(friction_map) / 64.0, 4)
    max_friction = round(max(friction_map), 4)
    return {
        "friction_map": friction_map,
        "friction_grid": friction_grid,
        "mean_friction": mean_friction,
        "max_friction": max_friction,
        "offending_zones": offending_zones,
    }


def build_palette_breakdown(palette_hist: Sequence[int]) -> List[Dict[str, Any]]:
    total = max(1, sum(int(x) for x in palette_hist))
    out = []
    for info, count in zip(PALETTE_BINS, palette_hist):
        c = int(count)
        out.append({
            "bin": info["bin"],
            "name": info["name"],
            "hex": info["hex"],
            "count": c,
            "ratio": round(c / float(total), 4),
            "percent": round(100.0 * c / float(total), 2),
        })
    return out


def lint_features(metrics: Dict[str, float], style_name: str, profiles: Dict[str, Any]) -> Dict[str, Any]:
    styles = profiles["styles"]
    if style_name not in styles:
        raise ValueError(f"Unknown style corridor '{style_name}'. Available: {', '.join(styles.keys())}")
    st = styles[style_name]
    contracts = st["contracts"]
    checks = []
    violations = []

    for feat, bounds in contracts.items():
        val = float(metrics[feat])
        lo = float(bounds["min"])
        hi = float(bounds["max"])
        tgt = float(bounds["target"])
        passed = lo <= val <= hi
        if val < lo:
            delta = round(lo - val, 4)
            remedy = bounds.get("advice_low", f"Increase {feat} by +{delta:.4f} to reach >= {lo:.4f}.")
        elif val > hi:
            delta = round(hi - val, 4)
            remedy = bounds.get("advice_high", f"Reduce {feat} by {delta:.4f} to reach <= {hi:.4f}.")
        else:
            delta = 0.0
            remedy = "Within corridor"

        entry = {
            "feature": feat,
            "label": METRIC_LABELS.get(feat, feat),
            "value": round(val, 4),
            "min": lo,
            "max": hi,
            "target": tgt,
            "passed": passed,
            "delta_to_bound": delta,
            "remediation": remedy,
        }
        checks.append(entry)
        if not passed:
            violations.append(entry)

    all_passed = len(violations) == 0
    return {
        "style": style_name,
        "label": st["label"],
        "passed": all_passed,
        "exit_code": 0 if all_passed else 2,
        "passed_count": len(checks) - len(violations),
        "total_count": len(checks),
        "checks": checks,
        "violations": violations,
    }


def build_revision_recipes(
    metrics: Dict[str, float],
    pillar: str,
    pillar_profile: Dict[str, Any],
    offending_zones: List[Dict[str, Any]],
    style_lint: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    recipes: List[Dict[str, Any]] = []
    seen_feats = set()

    if style_lint and style_lint["violations"]:
        for v in style_lint["violations"]:
            seen_feats.add(v["feature"])
            recipes.append({
                "source": f"style:{style_lint['style']}",
                "priority": "high",
                "feature": v["feature"],
                "label": v["label"],
                "current": v["value"],
                "target": v["target"],
                "bound": f"[{v['min']:.3f}, {v['max']:.3f}]",
                "delta": v["delta_to_bound"],
                "action": v["remediation"],
            })

    corridors = pillar_profile["corridors"]
    candidates = list(dict.fromkeys(pillar_profile["selected_features"] + ["bloom_tonal_span", "bloom_neg_space_ratio", "info_bpb_128", "bloom_bilateral_sym"]))
    scored_devs: List[Tuple[float, str, Dict[str, Any], float]] = []
    for f in candidates:
        if f in seen_feats:
            continue
        c = corridors[f]
        val = float(metrics[f])
        z_dev = 0.0
        if val < c["min"]:
            z_dev = (c["min"] - val) / max(1e-4, c["std"])
        elif val > c["max"]:
            z_dev = (val - c["max"]) / max(1e-4, c["std"])
        elif f not in ("info_bpb_128", "info_bpb_256", "bloom_tonal_span"):
            if c["direction"] == "higher" and f != "bloom_prop_balance" and val < c["target"]:
                z_dev = 0.35 * (c["target"] - val) / max(1e-4, c["std"])
            elif c["direction"] == "lower" and f != "bloom_neg_space_ratio" and val > c["target"]:
                z_dev = 0.35 * (val - c["target"]) / max(1e-4, c["std"])
        if z_dev > 0.15:
            scored_devs.append((z_dev, f, c, val))

    scored_devs.sort(key=lambda kv: kv[0], reverse=True)
    top_zone_str = ", ".join(f"{z['zone']} (r={z['row']},c={z['col']})" for z in offending_zones[:2])

    for z_dev, f, c, val in scored_devs[:4]:
        delta = round(c["target"] - val, 4)
        label = METRIC_LABELS.get(f, f)
        if f == "bloom_neg_space_ratio" and delta > 0:
            action = f"Increase calm negative space from {val:.3f} toward {c['target']:.3f}; simplify clutter in {top_zone_str}."
        elif f == "bloom_tonal_span" and delta < 0:
            action = f"Compress excessive tonal span from {val:.3f} toward {c['target']:.3f}; tame glare or deep shadows in {top_zone_str}."
        elif f == "info_bpb_128" and delta < 0:
            action = f"Reduce 128x128 algorithmic entropy from {val:.3f} to ~{c['target']:.3f} bpb by decluttering {top_zone_str}."
        elif f == "bloom_bilateral_sym" and delta > 0:
            action = f"Improve bilateral symmetry from {val:.3f} toward {c['target']:.3f}; balance {top_zone_str} against its mirror axis."
        elif f == "bloom_palette_entropy" and delta < 0:
            action = f"Consolidate color palette entropy from {val:.3f} toward {c['target']:.3f} by unifying accent hues."
        else:
            verb = "Raise" if delta > 0 else "Lower"
            action = f"{verb} {label} ({f}) from {val:.3f} toward {pillar} target {c['target']:.3f} ({delta:+.3f})."
        recipes.append({
            "source": f"pillar:{pillar}",
            "priority": "high" if z_dev >= 0.8 else "medium",
            "feature": f,
            "label": label,
            "current": round(val, 4),
            "target": round(c["target"], 4),
            "bound": f"[{c['min']:.3f}, {c['max']:.3f}]",
            "delta": delta,
            "action": action,
        })

    if not recipes:
        recipes.append({
            "source": f"pillar:{pillar}",
            "priority": "low",
            "feature": "all",
            "label": "Corridor Alignment",
            "current": 1.0,
            "target": 1.0,
            "bound": "pass",
            "delta": 0.0,
            "action": f"Composition sits cleanly inside {pillar} structural corridors; monitor {top_zone_str} for minor refinement.",
        })
    return recipes


def build_critique_result(
    extracted: Dict[str, Any],
    pillar_arg: str = "auto",
    style_arg: Optional[str] = None,
    filename_override: Optional[str] = None,
) -> Dict[str, Any]:
    profiles = load_profiles()
    metrics = extracted["metrics"]
    maps = extracted["maps"]

    if pillar_arg == "auto":
        effective_pillar, pillar_distances = detect_best_pillar(metrics, profiles)
    else:
        if pillar_arg not in profiles["pillars"]:
            raise ValueError(f"Unknown pillar '{pillar_arg}'. Choose auto or one of {profiles['all_pillars']}")
        effective_pillar = pillar_arg
        _, pillar_distances = detect_best_pillar(metrics, profiles)

    pillar_profile = profiles["pillars"][effective_pillar]
    scoring = score_for_pillar(metrics, effective_pillar, profiles)
    friction = compute_friction_map(metrics, maps, pillar_profile)
    palette = build_palette_breakdown(maps["palette_hist"])
    style_lint = lint_features(metrics, style_arg, profiles) if style_arg else None
    recipes = build_revision_recipes(metrics, effective_pillar, pillar_profile, friction["offending_zones"], style_lint)

    rounded_metrics = {k: round(float(v), 6) for k, v in metrics.items()}
    return {
        "schema_version": "design.v2.critique.v1",
        "filename": filename_override or extracted["src"].name,
        "requested_pillar": pillar_arg,
        "pillar": effective_pillar,
        "pillar_label": pillar_profile["label"],
        "pillar_distances": pillar_distances,
        "score": scoring["score"],
        "design_prob": scoring["design_prob"],
        "corridor_fit": scoring["corridor_fit"],
        "score_components": scoring["components"],
        "mean_friction": friction["mean_friction"],
        "max_friction": friction["max_friction"],
        "friction_map": friction["friction_map"],
        "friction_grid": friction["friction_grid"],
        "offending_zones": friction["offending_zones"],
        "palette": palette,
        "quadrant_mass": [round(float(x), 4) for x in maps["quadrant_mass"]],
        "tile_energy": [round(float(x), 4) for x in maps["tile_energy"]],
        "tile_sym_err": [round(float(x), 4) for x in maps["tile_sym_err"]],
        "tile_lum": [round(float(x), 4) for x in maps["tile_lum"]],
        "tile_sat": [round(float(x), 4) for x in maps["tile_sat"]],
        "metrics": rounded_metrics,
        "style_lint": style_lint,
        "recipes": recipes,
        "gpu_device": maps["device"],
        "gpu_ms": round(maps["gpu_ms"], 4),
    }


def build_diff_result(
    before_critique: Dict[str, Any],
    after_critique: Dict[str, Any],
) -> Dict[str, Any]:
    deltas: Dict[str, float] = {}
    for k, bv in before_critique["metrics"].items():
        av = after_critique["metrics"][k]
        deltas[k] = round(float(av) - float(bv), 6)

    delta_score = round(after_critique["score"] - before_critique["score"], 2)
    delta_friction = round(after_critique["mean_friction"] - before_critique["mean_friction"], 4)
    delta_tiles = [
        round(a - b, 4)
        for a, b in zip(after_critique["friction_map"], before_critique["friction_map"])
    ]
    delta_grid = [delta_tiles[r * 8:(r + 1) * 8] for r in range(8)]
    improved_tiles = sum(1 for d in delta_tiles if d <= -0.015)
    regressed_tiles = sum(1 for d in delta_tiles if d >= 0.015)
    unchanged_tiles = 64 - improved_tiles - regressed_tiles

    if (delta_friction <= -0.015 and delta_score >= -0.5) or (delta_score >= 2.0 and delta_friction <= 0.0):
        verdict = "IMPROVED"
    elif (delta_friction >= 0.015 and delta_score <= 0.5) or (delta_score <= -2.0 and delta_friction >= 0.0):
        verdict = "REGRESSED"
    else:
        verdict = "MIXED_TRADEOFF"

    return {
        "schema_version": "design.v2.diff.v1",
        "pillar": before_critique["pillar"],
        "verdict": verdict,
        "delta_score": delta_score,
        "delta_friction": delta_friction,
        "before_score": before_critique["score"],
        "after_score": after_critique["score"],
        "before_friction": before_critique["mean_friction"],
        "after_friction": after_critique["mean_friction"],
        "improved_tiles": improved_tiles,
        "regressed_tiles": regressed_tiles,
        "unchanged_tiles": unchanged_tiles,
        "delta_tile_friction": delta_tiles,
        "delta_tile_grid": delta_grid,
        "deltas": deltas,
        "before": before_critique,
        "after": after_critique,
    }


def _hist_entropy(counts: Sequence[float]) -> float:
    tot = sum(counts)
    if tot <= 1e-12:
        return 0.0
    ent = 0.0
    for c in counts:
        p = c / tot
        if p > 1e-12:
            ent -= p * math.log2(p)
    return ent


def compute_compat_pair(
    ctx_item: Dict[str, Any],
    cand_item: Dict[str, Any],
    workdir: pathlib.Path,
    cand_name: Optional[str] = None,
) -> Dict[str, Any]:
    ncd_val = info_ncd(
        ctx_item["streams_dir"] / "hilbert_y256.bin",
        cand_item["streams_dir"] / "hilbert_y256.bin",
        workdir / "compat_ncd.json",
    )
    ctx_hist = [float(x) for x in ctx_item["maps"]["palette_hist"]]
    cand_hist = [float(x) for x in cand_item["maps"]["palette_hist"]]
    ctx_tot = max(1.0, sum(ctx_hist))
    cand_tot = max(1.0, sum(cand_hist))
    comp_hist = [0.5 * (a / ctx_tot) + 0.5 * (b / cand_tot) for a, b in zip(ctx_hist, cand_hist)]

    ctx_ent = float(ctx_item["metrics"]["bloom_palette_entropy"])
    cand_ent = float(cand_item["metrics"]["bloom_palette_entropy"])
    comp_ent = _hist_entropy(comp_hist)
    delta_pal_ent = comp_ent - ctx_ent
    palette_js_div = max(0.0, comp_ent - 0.5 * (ctx_ent + cand_ent))

    ctx_lum = float(ctx_item["metrics"]["bloom_mean_lum"])
    cand_lum = float(cand_item["metrics"]["bloom_mean_lum"])
    tonal_contrast_sep = abs(ctx_lum - cand_lum)

    ctx_bpb = float(ctx_item["metrics"]["info_bpb_128"])
    cand_bpb = float(cand_item["metrics"]["info_bpb_128"])
    texture_freq_mismatch = abs(ctx_bpb - cand_bpb)

    ctx_e = sum(ctx_item["maps"]["tile_energy"]) / 64.0
    cand_e = sum(cand_item["maps"]["tile_energy"]) / 64.0
    edge_density_mismatch = abs(ctx_e - cand_e)

    # Clash penalty: increases when palette Jensen-Shannon divergence is high,
    # composite entropy exceeds calm corridor (>2.0 bits), texture frequency clashes,
    # or both inputs are dense/high-entropy textures.
    pal_penalty = palette_js_div * 1.15 + max(0.0, comp_ent - 2.05) * 0.70
    tex_penalty = max(0.0, texture_freq_mismatch - 0.80) * 0.45
    busy_overlap = max(0.0, min(ctx_bpb, cand_bpb) - 4.8) * 0.35
    sat_clash = max(0.0, (float(ctx_item["metrics"]["bloom_mean_sat"]) + float(cand_item["metrics"]["bloom_mean_sat"])) - 0.65) * 0.85
    ncd_penalty = max(0.0, ncd_val - 0.985) * 12.0

    # Harmonious bonus for gentle tonal contrast separation without excessive glare
    tonal_bonus = 0.12 if (0.03 <= tonal_contrast_sep <= 0.38) else 0.0
    clash_index = max(0.0, pal_penalty + tex_penalty + busy_overlap + sat_clash + ncd_penalty - tonal_bonus)
    compat_score = round(clamp(100.0 * math.exp(-0.65 * clash_index), 0.0, 100.0), 2)

    if clash_index >= 0.95 or texture_freq_mismatch >= 2.2 or comp_ent >= 2.45:
        verdict = "PATTERN_CLASH"
    elif clash_index >= 0.58 or delta_pal_ent >= 0.55 or texture_freq_mismatch >= 1.35:
        verdict = "CAUTION"
    else:
        verdict = "HARMONIOUS"

    notes = []
    if palette_js_div >= 0.35 or delta_pal_ent >= 0.45:
        notes.append(f"Composite palette diverges (JSD={palette_js_div:.3f} bits, Δpalette_entropy={delta_pal_ent:+.3f} bits).")
    else:
        notes.append(f"Palette integrates smoothly (JSD={palette_js_div:.3f} bits, Δpalette_entropy={delta_pal_ent:+.3f} bits).")
    if texture_freq_mismatch >= 1.35:
        notes.append(f"Texture density mismatch of {texture_freq_mismatch:.3f} bpb at 128x128 scale.")
    else:
        notes.append(f"Compatible surface texture frequency (Δbpb_128={texture_freq_mismatch:.3f}).")
    if tonal_contrast_sep < 0.04:
        notes.append("Very close luminance values; add slight tonal separation so the piece does not blend flatly.")
    elif tonal_contrast_sep > 0.45:
        notes.append("High tonal contrast separation; ensure lighting bridges context and candidate.")
    else:
        notes.append(f"Balanced tonal contrast separation ({tonal_contrast_sep:.3f}).")

    return {
        "schema_version": "design.v2.compat.v1",
        "context": ctx_item["src"].name,
        "candidate": cand_name or cand_item["src"].name,
        "verdict": verdict,
        "compat_score": compat_score,
        "clash_index": round(clash_index, 4),
        "ncd": round(ncd_val, 5),
        "context_palette_entropy": round(ctx_ent, 4),
        "candidate_palette_entropy": round(cand_ent, 4),
        "composite_palette_entropy": round(comp_ent, 4),
        "delta_palette_entropy": round(delta_pal_ent, 4),
        "palette_js_divergence": round(palette_js_div, 4),
        "tonal_contrast_sep": round(tonal_contrast_sep, 4),
        "texture_freq_mismatch": round(texture_freq_mismatch, 4),
        "edge_density_mismatch": round(edge_density_mismatch, 4),
        "notes": notes,
    }


def _decode_b64_to_file(b64_str: str, dst_dir: pathlib.Path, stem: str, filename_hint: Optional[str] = None) -> pathlib.Path:
    if not b64_str or not isinstance(b64_str, str):
        raise ValueError(f"Missing base64 payload for {stem}")
    ext = ".png"
    payload = b64_str.strip()
    if payload.startswith("data:") and "," in payload:
        header, payload = payload.split(",", 1)
        if "jpeg" in header or "jpg" in header:
            ext = ".jpg"
        elif "webp" in header:
            ext = ".webp"
    elif filename_hint:
        suf = pathlib.Path(filename_hint).suffix.lower()
        if suf in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".rgb24", ".rgba8"):
            ext = suf
    try:
        raw = base64.b64decode(payload, validate=False)
    except binascii.Error as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    if not raw:
        raise ValueError("Empty decoded image payload")
    out = dst_dir / f"{stem}{ext}"
    out.write_bytes(raw)
    return out


# --------------------------- CLI Subcommands ---------------------------

def cmd_critique(args: argparse.Namespace) -> int:
    img = pathlib.Path(args.image).resolve()
    if not img.is_file():
        print(f"Image not found: {img}", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="design_critique_") as td:
        extracted = extract_batch_features([img], pathlib.Path(td))[0]
    res = build_critique_result(extracted, pillar_arg=args.pillar, style_arg=args.style)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"=== DESIGN v2.0 Critique: {res['filename']} ===")
        print(f"Pillar: {res['pillar']} ({res['pillar_label']}) | Score: {res['score']:.1f}/100 | Corridor Fit: {res['corridor_fit']:.1f}% | Mean Friction: {res['mean_friction']:.3f}")
        if res["style_lint"]:
            sl = res["style_lint"]
            print(f"Style Lint [{sl['style']}]: {'PASS' if sl['passed'] else 'FAIL'} ({sl['passed_count']}/{sl['total_count']})")
        print("Top Friction Zones:")
        for z in res["offending_zones"][:3]:
            print(f"  - {z['zone']} (r={z['row']},c={z['col']}): friction={z['friction']:.3f} ({z['reason']})")
        print("Revision Recipes:")
        for r in res["recipes"]:
            print(f"  [{r['priority'].upper()}] {r['action']}")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    b_path = pathlib.Path(args.before).resolve()
    a_path = pathlib.Path(args.after).resolve()
    for p in (b_path, a_path):
        if not p.is_file():
            print(f"Image not found: {p}", file=sys.stderr)
            return 1
    with tempfile.TemporaryDirectory(prefix="design_diff_") as td:
        ext = extract_batch_features([b_path, a_path], pathlib.Path(td))
    before_res = build_critique_result(ext[0], pillar_arg=args.pillar, style_arg=args.style)
    after_res = build_critique_result(ext[1], pillar_arg=before_res["pillar"], style_arg=args.style)
    res = build_diff_result(before_res, after_res)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"=== DESIGN v2.0 A/B Diff ({res['pillar']}) ===")
        print(f"Verdict: {res['verdict']} | Score: {res['before_score']:.1f} -> {res['after_score']:.1f} ({res['delta_score']:+.2f}) | Friction: {res['before_friction']:.3f} -> {res['after_friction']:.3f} ({res['delta_friction']:+.4f})")
        print(f"Tiles: {res['improved_tiles']} improved, {res['regressed_tiles']} regressed, {res['unchanged_tiles']} unchanged")
    return 0


def cmd_rank(args: argparse.Namespace) -> int:
    paths = [pathlib.Path(p).resolve() for p in args.images]
    for p in paths:
        if not p.is_file():
            print(f"Image not found: {p}", file=sys.stderr)
            return 1
    with tempfile.TemporaryDirectory(prefix="design_rank_") as td:
        ext_list = extract_batch_features(paths, pathlib.Path(td))
    ranked = []
    for ext in ext_list:
        crit = build_critique_result(ext, pillar_arg=args.pillar, style_arg=args.style)
        style_ok = True if not crit["style_lint"] else bool(crit["style_lint"]["passed"])
        rank_key = crit["score"] - (0.0 if style_ok else 15.0) - 10.0 * crit["mean_friction"]
        ranked.append({
            "image": str(ext["src"]),
            "filename": crit["filename"],
            "pillar": crit["pillar"],
            "score": crit["score"],
            "corridor_fit": crit["corridor_fit"],
            "mean_friction": crit["mean_friction"],
            "style_passed": style_ok,
            "composite_rank_score": round(rank_key, 2),
            "key_metrics": {
                "bloom_tonal_span": crit["metrics"]["bloom_tonal_span"],
                "bloom_neg_space_ratio": crit["metrics"]["bloom_neg_space_ratio"],
                "bloom_bilateral_sym": crit["metrics"]["bloom_bilateral_sym"],
                "info_bpb_128": crit["metrics"]["info_bpb_128"],
            },
        })
    ranked.sort(key=lambda r: (r["composite_rank_score"], r["score"], -r["mean_friction"]), reverse=True)
    if args.top is not None and args.top > 0:
        ranked = ranked[:args.top]
    for idx, r in enumerate(ranked, 1):
        r["rank"] = idx

    out = {
        "schema_version": "design.v2.rank.v1",
        "pillar": args.pillar,
        "style": args.style,
        "total_candidates": len(paths),
        "returned": len(ranked),
        "rankings": ranked,
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"=== DESIGN v2.0 Batch Rank ({len(ranked)}/{len(paths)}) ===")
        for r in ranked:
            st = "PASS" if r["style_passed"] else "FAIL"
            print(f"  #{r['rank']} {r['filename']:<24} pillar={r['pillar']:<12} score={r['score']:5.1f} friction={r['mean_friction']:.3f} style={st}")
    return 0


def cmd_compat(args: argparse.Namespace) -> int:
    ctx_path = pathlib.Path(args.context_image).resolve()
    cand_paths = [pathlib.Path(p).resolve() for p in args.candidate_images]
    for p in [ctx_path] + cand_paths:
        if not p.is_file():
            print(f"Image not found: {p}", file=sys.stderr)
            return 1
    with tempfile.TemporaryDirectory(prefix="design_compat_") as td:
        tmpdir = pathlib.Path(td)
        ext_list = extract_batch_features([ctx_path] + cand_paths, tmpdir)
        ctx_item = ext_list[0]
        results = []
        for idx, cand_item in enumerate(ext_list[1:]):
            cdir = tmpdir / f"compat_{idx}"
            cdir.mkdir(parents=True, exist_ok=True)
            results.append(compute_compat_pair(ctx_item, cand_item, cdir))

    out = results[0] if len(results) == 1 else {
        "schema_version": "design.v2.compat_batch.v1",
        "context": ctx_path.name,
        "results": results,
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        for r in results:
            print(f"=== Compat: {r['context']} + {r['candidate']} -> {r['verdict']} ({r['compat_score']:.1f}/100) ===")
            print(f"  NCD={r['ncd']:.4f} | ΔPaletteEntropy={r['delta_palette_entropy']:+.3f} | TonalSep={r['tonal_contrast_sep']:.3f} | TexMismatch={r['texture_freq_mismatch']:.3f}")
            for n in r["notes"]:
                print(f"  - {n}")
    return 0


def cmd_lint(args: argparse.Namespace) -> int:
    img = pathlib.Path(args.image).resolve()
    if not img.is_file():
        print(f"Image not found: {img}", file=sys.stderr)
        return 1
    profiles = load_profiles()
    with tempfile.TemporaryDirectory(prefix="design_lint_") as td:
        ext = extract_batch_features([img], pathlib.Path(td))[0]
    lint_res = lint_features(ext["metrics"], args.style, profiles)
    lint_res["schema_version"] = "design.v2.lint.v1"
    lint_res["filename"] = img.name
    if args.json:
        print(json.dumps(lint_res, indent=2))
    else:
        status = "PASS" if lint_res["passed"] else "FAIL"
        print(f"=== DESIGN v2.0 Lint [{lint_res['style']}]: {img.name} -> {status} ({lint_res['passed_count']}/{lint_res['total_count']}) ===")
        for c in lint_res["checks"]:
            mark = "OK" if c["passed"] else "FAIL"
            print(f"  [{mark}] {c['feature']}: {c['value']:.4f} in [{c['min']:.3f}, {c['max']:.3f}] -> {c['remediation']}")
    return lint_res["exit_code"]


# --------------------------- Offline Studio HTTP Server ---------------------------

class StudioHandler(BaseHTTPRequestHandler):
    server_version = "DESIGN-Studio/2.0"

    def log_message(self, format: str, *args: Any) -> None:
        if os.environ.get("DESIGN_STUDIO_QUIET", "0") != "1":
            super().log_message(format, *args)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = (json.dumps(obj) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 25 * 1024 * 1024:
            raise ValueError(f"Invalid Content-Length: {length}")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        req_path = urllib.parse.unquote(parsed.path)

        if req_path == "/api/health":
            self._send_json({"status": "ok", "version": "2.0"})
            return
        if req_path == "/api/profiles":
            self._send_json(load_profiles())
            return
        if req_path == "/api/study":
            if not STUDY_PATH.is_file():
                self._send_json({"error": "design_study_results.json not found"}, status=404)
                return
            raw = STUDY_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)
            return

        rel = "web/index.html" if req_path in ("/", "") else req_path.lstrip("/")
        target = (ROOT / rel).resolve()
        try:
            target.relative_to(ROOT.resolve())
        except ValueError:
            self._send_json({"error": "Forbidden"}, status=403)
            return
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            self._send_json({"error": f"Not found: {req_path}"}, status=404)
            return

        ctype, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        req_path = parsed.path
        try:
            body = self._read_json_body()
            if req_path == "/api/critique":
                fname = body.get("filename") or "upload.png"
                pillar = body.get("pillar") or "auto"
                style = body.get("style") or None
                with tempfile.TemporaryDirectory(prefix="studio_crit_") as td:
                    tdir = pathlib.Path(td)
                    img_p = _decode_b64_to_file(body["image_b64"], tdir, "input", fname)
                    ext = extract_batch_features([img_p], tdir)[0]
                res = build_critique_result(ext, pillar_arg=pillar, style_arg=style, filename_override=fname)
                self._send_json(res)
                return

            if req_path == "/api/diff":
                pillar = body.get("pillar") or "auto"
                style = body.get("style") or None
                b_name = body.get("before_filename") or "before.png"
                a_name = body.get("after_filename") or "after.png"
                with tempfile.TemporaryDirectory(prefix="studio_diff_") as td:
                    tdir = pathlib.Path(td)
                    b_p = _decode_b64_to_file(body["before_b64"], tdir, "before", b_name)
                    a_p = _decode_b64_to_file(body["after_b64"], tdir, "after", a_name)
                    ext = extract_batch_features([b_p, a_p], tdir)
                b_crit = build_critique_result(ext[0], pillar_arg=pillar, style_arg=style, filename_override=b_name)
                a_crit = build_critique_result(ext[1], pillar_arg=b_crit["pillar"], style_arg=style, filename_override=a_name)
                self._send_json(build_diff_result(b_crit, a_crit))
                return

            if req_path == "/api/compat":
                c_name = body.get("context_filename") or "context.png"
                k_name = body.get("candidate_filename") or "candidate.png"
                with tempfile.TemporaryDirectory(prefix="studio_compat_") as td:
                    tdir = pathlib.Path(td)
                    ctx_p = _decode_b64_to_file(body["context_b64"], tdir, "context", c_name)
                    cand_p = _decode_b64_to_file(body["candidate_b64"], tdir, "candidate", k_name)
                    ext = extract_batch_features([ctx_p, cand_p], tdir)
                    res = compute_compat_pair(ext[0], ext[1], tdir, cand_name=k_name)
                    res["context"] = c_name
                self._send_json(res)
                return

            if req_path == "/api/lint":
                style = body.get("style")
                if not style:
                    raise ValueError("Missing 'style' parameter")
                fname = body.get("filename") or "lint.png"
                with tempfile.TemporaryDirectory(prefix="studio_lint_") as td:
                    tdir = pathlib.Path(td)
                    img_p = _decode_b64_to_file(body["image_b64"], tdir, "lint", fname)
                    ext = extract_batch_features([img_p], tdir)[0]
                res = lint_features(ext["metrics"], style, load_profiles())
                res["filename"] = fname
                self._send_json(res)
                return

            self._send_json({"error": f"Unknown endpoint: {req_path}"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def create_studio_server(host: str = "127.0.0.1", port: int = 8767) -> ThreadingHTTPServer:
    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    return ReusableThreadingHTTPServer((host, port), StudioHandler)


def cmd_studio(args: argparse.Namespace) -> int:
    check_binaries()
    load_profiles()
    srv = create_studio_server(host=args.host, port=args.port)
    actual_port = srv.server_address[1]
    print(f"DESIGN v2.0 Offline Studio listening at http://{args.host}:{actual_port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down studio server.")
    finally:
        srv.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DESIGN v2.0 Practical Design Critique & Studio CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("critique", help="Critique a single image with pillar-aware scoring & 8x8 friction map")
    pc.add_argument("image")
    pc.add_argument("--pillar", default="auto", choices=["auto", "architecture", "fashion", "spatial", "landscape", "craft"])
    pc.add_argument("--style", default=None, help="Optional style corridor contract to evaluate simultaneously")
    pc.add_argument("--json", action="store_true")
    pc.set_defaults(func=cmd_critique)

    pd = sub.add_parser("diff", help="Compare Before vs After revision with 8x8 delta friction heatmap")
    pd.add_argument("before")
    pd.add_argument("after")
    pd.add_argument("--pillar", default="auto", choices=["auto", "architecture", "fashion", "spatial", "landscape", "craft"])
    pd.add_argument("--style", default=None)
    pd.add_argument("--json", action="store_true")
    pd.set_defaults(func=cmd_diff)

    pr = sub.add_parser("rank", help="Rank multiple candidate designs using batch Metal GPU + INFO")
    pr.add_argument("images", nargs="+")
    pr.add_argument("--pillar", default="auto", choices=["auto", "architecture", "fashion", "spatial", "landscape", "craft"])
    pr.add_argument("--style", default=None)
    pr.add_argument("--top", type=int, default=None)
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=cmd_rank)

    pm = sub.add_parser("compat", help="Evaluate material/object compatibility against a target context image")
    pm.add_argument("context_image")
    pm.add_argument("candidate_images", nargs="+")
    pm.add_argument("--json", action="store_true")
    pm.set_defaults(func=cmd_compat)

    pl = sub.add_parser("lint", help="Deterministic Design Linter against a Style Corridor Contract (exit 0 PASS / 2 FAIL)")
    pl.add_argument("image")
    pl.add_argument("--style", required=True)
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(func=cmd_lint)

    ps = sub.add_parser("studio", help="Start 100%% offline Local Design Studio HTTP server")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8767)
    ps.set_defaults(func=cmd_studio)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
