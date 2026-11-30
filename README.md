# DESIGN — Algorithmic Information (`INFO`) × Metal 3 Tectonic-Spatial (`BLOOM`) Analysis & Local Design Studio

Empirical, formally verified, and offline-first Design & Craft evaluation engine pairing **Algorithmic Information Theory (`INFO` Multi-Scale Hutter MDL / Mirror-Hilbert Curves / NCD / Causal MDL)** with **Apple M1 Metal 3 GPU Tectonic-Spatial Vision (`BLOOM` Shaders & 8×8 Spatial Maps)**.

## v1.0 Empirical Benchmark (`n=80` Main + `n=16` Zero-Shot Craft)

Across `96` metadata-stripped (`256×256` Lanczos, `≤ 1` image per artist/uploader/object) items — `40` Curated Design & Craft (`10` Architecture, `10` Fashion, `10` Spatial Interiors, `10` Landscape Gardens) vs. `40` Everyday Uncurated Controls, plus `16` Zero-Shot Ceramic & Industrial Craft holdouts:

| Pipeline | #Feat | LOOCV Acc | LOOCV AUC | 5-Fold Acc | 5-Fold AUC | Zero-Shot Craft (`n=16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`INFO`-Only** (`all` / `top3`) | 11 / 3 | `53.8%` / `57.5%` | `0.5713` / `0.5994` | `52.5%` / `61.3%` | `0.5737` / `0.6238` | `87.5%` (`0.8016`) / **`100.0%` (`0.9563`)** |
| **`BLOOM`-Only (Apple M1 GPU)** (`all` / `top3`) | 10 / 3 | `60.0%` / **`65.0%`** | **`0.6963`** / `0.6900` | `62.5%` / `63.7%` | `0.6806` / **`0.7087`** | `81.2%` (`0.8125`) / `87.5%` (`0.8906`) |
| **`INFO ⊕ BLOOM` Fusion** (`all` / `top3`) | 21 / **6** | `60.0%` / `63.7%` | `0.6687` / `0.6706` | `61.3%` / **`66.2%`** | `0.6694` / `0.7013` | `75.0%` (`0.7516`) / `87.5%` (`0.8969`) |

- **Design Restraint & Negative Space (`BLOOM` + `INFO`)**: Curated design exhibits tighter tonal restraint (`bloom_tonal_span`: `0.5618` vs `0.6568`, $d=-0.703, p=0.0025$), $2.8\times$ more calm negative space (`bloom_neg_space_ratio`: `0.1727` vs `0.0621`, $d=+0.689, p=0.0045$), stronger edge focus (`bloom_focus_ratio`: `5.5971` vs `2.9894`, $d=+0.658, p=0.0045$), lower `128×128` algorithmic entropy (`info_bpb_128`: `5.4402` vs `6.0369` bpb, $d=-0.643, p=0.0040$), and higher bilateral symmetry (`bloom_bilateral_sym`: `0.7557` vs `0.7143`, $d=+0.637, p=0.0080$).
- **Zero-Shot Craft Generalization (`n=16`)**: Without seeing any ceramic or furniture during training, **`INFO_top3` scores `16/16` (`100.0%`, Craft-vs-Control AUC `0.9563`)** and `FUSION_top3` scores `14/16` (`87.5%`, AUC `0.8969`).

---

## DESIGN v2.0 — Pillar-Aware Engine, 8×8 Friction Maps & Offline Studio

DESIGN v2.0 upgrades the benchmark into a practical local critique, revision-diff, material-compatibility, and formal style-linting toolkit ([`tools/design_tool.py`](tools/design_tool.py), [`tools/style_profiles.json`](tools/style_profiles.json), [`web/index.html`](web/index.html)):

| Subcommand | Capability | Key Output & Verified v2.0 Behavior ([`build/design_v2_eval.json`](build/design_v2_eval.json)) |
| :--- | :--- | :--- |
| **`critique`** | Pillar-aware (`auto`, `architecture`, `fashion`, `spatial`, `landscape`, `craft`) scoring, 8×8 GPU friction heatmap, 12-bin palette, & revision recipes | `96`-image Metal 3 `--maps` batch runs in **`263.03 ms`** (`Apple M1`, `maps_parity_max_delta = 0.0`); `fashion_01.jpg` scores `80.07` |
| **`diff`** | Side-by-side Before / After comparison with `22`-metric deltas & `8×8` tile improvement/regression matrix | Controlled `ctrl_01_before.png` → `ctrl_01_clean_after.png`: **`IMPROVED`** (`score` `37.94 → 52.62`, `+14.68`; `mean_friction` `0.6342 → 0.4995`, `-0.1347`; `33` improved / `24` regressed tiles) |
| **`rank`** | Batch candidate ranking via Metal 3 GPU `--batch --maps` + `INFO` | Ranks `#1 fashion_01.jpg (80.07)` above `#4 ctrl_01.png (37.94)` |
| **`compat`** | Material / object placement compatibility (`INFO` `NCD` + composite `Δpalette_entropy` + tonal separation + texture frequency mismatch) | `fashion_01.rgba8 + craft_b_02.rgba8` → **`HARMONIOUS`** (`72.64`, `NCD=0.99093`, `ΔH=+0.1605`, `tex_mismatch=0.1953`); `+ ctrl_10.rgba8` → **`PATTERN_CLASH`** (`39.01`, `NCD=0.99579`, `ΔH=+0.6440`, `tex_mismatch=3.0740`) |
| **`lint`** | Deterministic Design Linter against 5 Style Corridor Contracts (`wabi-sabi`, `bauhaus`, `classical-symmetry`, `nordic-minimal`, `maximalist-heritage`) | `lint --style nordic-minimal`: `fashion_01.rgba8` exits **`0`** (`5/5 PASS`); `ctrl_01.rgba8` exits **`2`** (`2/5 FAIL`: `bloom_neg_space_ratio`, `bloom_palette_entropy`, `bloom_tonal_span`) |
| **`studio`** | 100% offline HTTP server (`http://127.0.0.1:8767/`) serving the 4-tab Local Design Studio + JSON endpoints | Verified all 6 routes (`GET /api/profiles`, `GET /api/study`, `POST /api/{critique,diff,compat,lint}`) returning `200 OK` |

### v2.0 Pillar-Conditioned Recall vs. v1.0 Global Hyperplane (`n=80` In-Fold CV + `n=16` Craft)

| Metric | v1.0 Global `FUSION_all` | v2.0 Pillar-Conditioned (LOOCV) | v2.0 Pillar-Conditioned (5-Fold) |
| :--- | :---: | :---: | :---: |
| **`fashion`** ($n=10$) | `90.0%` | **`100.0%`** (`+10.0 pp`) | **`100.0%`** |
| **`architecture`** ($n=10$) | `60.0%` | **`70.0%`** (`+10.0 pp`) | **`80.0%`** |
| **`spatial`** ($n=10$) | `30.0%` | **`70.0%`** (`+40.0 pp`) | **`60.0%`** |
| **`landscape`** ($n=10$) | `50.0%` | **`70.0%`** (`+20.0 pp`) | **`80.0%`** |
| **4-Pillar Mean Recall** | `57.5%` | **`77.5%`** | **`80.0%`** |
| **Overall Accuracy / AUC ($n=80$)** | `60.0%` (`0.6687`) | **`65.0%`** (`0.6519`, Ctrl Spec `52.5%`) | `60.0%` (`0.6381`) |
| **Zero-Shot Craft ($n=16$)** | `75.0%` (`0.7516`) | **`14/16` (`87.5%`, AUC `0.8156`; ceramic `100.0%`, industrial `75.0%`)** | — |

---

## Architecture & Verification

- `FLOW v10.2.0` Specs: [`spec/design_arena.fspec`](spec/design_arena.fspec), [`spec/design_contract.fspec`](spec/design_contract.fspec), [`spec/design_style_contract.fspec`](spec/design_style_contract.fspec), [`spec/design_mirror_step_a.fasm`](spec/design_mirror_step_a.fasm) / [`b.fasm`](spec/design_mirror_step_b.fasm)
- Pure-GPR Ring-0 & CLI: [`include/design_ring0.h`](include/design_ring0.h), [`csrc/design_ring0.c`](csrc/design_ring0.c), [`csrc/design_cli.c`](csrc/design_cli.c)
- `BLOOM` Metal 3 GPU Vision Pipeline: [`shaders/design_bloom.metal`](shaders/design_bloom.metal), [`csrc/design_bloom_gpu.mm`](csrc/design_bloom_gpu.mm)
- Lean 4.36.0 & Z3 Proofs: [`theory/lean/Design/DesignTheory.lean`](theory/lean/Design/DesignTheory.lean) (`12` Pure-`Init` theorems), [`proofs/design_invariants.smt2`](proofs/design_invariants.smt2) (`8` QF_BV checks)
- v2.0 Tooling, Profiles & E2E Suite: [`tools/design_tool.py`](tools/design_tool.py), [`tools/style_profiles.json`](tools/style_profiles.json), [`tools/test_v2_suite.py`](tools/test_v2_suite.py)
- Corpus, Full Report & Offline Studio UI: [`docs/CORPUS_MANIFEST.json`](docs/CORPUS_MANIFEST.json), [`docs/DESIGN_STUDY.md`](docs/DESIGN_STUDY.md), [`web/index.html`](web/index.html)

```sh
make clean && make test && make v2-test          # Full formal/GPR/Metal/Auditor proofs + v2.0 E2E evaluation
make studio                                      # Launch 100% offline Local Design Studio at http://127.0.0.1:8767/

python3 tools/design_tool.py critique photo.jpg --pillar auto --style nordic-minimal
python3 tools/design_tool.py diff before.png after.png --pillar spatial
python3 tools/design_tool.py rank cand1.jpg cand2.jpg cand3.jpg --top 3
python3 tools/design_tool.py compat room.jpg chair.jpg
python3 tools/design_tool.py lint photo.jpg --style wabi-sabi
```

## License

MIT License — see [LICENSE](LICENSE).
