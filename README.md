# DESIGN — Algorithmic Information (`INFO`) × Metal 3 Tectonic-Spatial (`BLOOM`) Analysis of Design & Craft

Empirical & formally verified study comparing **Algorithmic Information Theory (`INFO` Multi-Scale Hutter MDL / Mirror-Hilbert Curves / NCD / Causal MDL)** against **Apple M1 Metal 3 GPU Tectonic-Spatial Composition Parsing (`BLOOM` Vision Shaders)** across `96` metadata-stripped (`256×256` Lanczos, `≤ 1` image per artist/uploader/object) items: `40` Curated Design & Craft (`10` Architecture, `10` Fashion, `10` Spatial Interiors, `10` Landscape Gardens) vs. `40` Everyday Uncurated Controls, plus `16` Zero-Shot Ceramic & Industrial Craft holdouts.

## Key Findings (`n=80` Main + `n=16` Zero-Shot Craft)

| Pipeline | #Feat | LOOCV Acc | LOOCV AUC | 5-Fold Acc | 5-Fold AUC | Zero-Shot Craft (`n=16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`INFO`-Only** (`all` / `top3`) | 11 / 3 | `53.8%` / `57.5%` | `0.5713` / `0.5994` | `52.5%` / `61.3%` | `0.5737` / `0.6238` | `87.5%` (`0.8016`) / **`100.0%` (`0.9563`)** |
| **`BLOOM`-Only (Apple M1 GPU)** (`all` / `top3`) | 10 / 3 | `60.0%` / **`65.0%`** | **`0.6963`** / `0.6900` | `62.5%` / `63.7%` | `0.6806` / **`0.7087`** | `81.2%` (`0.8125`) / `87.5%` (`0.8906`) |
| **`INFO ⊕ BLOOM` Fusion** (`all` / `top3`) | 21 / **6** | `60.0%` / `63.7%` | `0.6687` / `0.6706` | `61.3%` / **`66.2%`** | `0.6694` / `0.7013` | `75.0%` (`0.7516`) / `87.5%` (`0.8969`) |

- **Design Restraint & Negative Space (`BLOOM` + `INFO`)**: Curated design exhibits tighter tonal restraint (`bloom_tonal_span`: `0.5618` vs `0.6568`, $d=-0.703, p=0.0025$), $2.8\times$ more calm negative space (`bloom_neg_space_ratio`: `0.1727` vs `0.0621`, $d=+0.689, p=0.0045$), stronger edge focus (`bloom_focus_ratio`: `5.5971` vs `2.9894`, $d=+0.658, p=0.0045$), lower `128×128` algorithmic entropy (`info_bpb_128`: `5.4402` vs `6.0369` bpb, $d=-0.643, p=0.0040$), and higher bilateral symmetry (`bloom_bilateral_sym`: `0.7557` vs `0.7143`, $d=+0.637, p=0.0080$).
- **4-Pillar Divergence (LOOCV `FUSION_all` / `FUSION_top3`)**:
  - `fashion` ($n=10$): `90.0%` / **`100.0%`** (`INFO_all` `100.0%`, `BLOOM_all` `90.0%`).
  - `architecture` ($n=10$): **`60.0%`** / `50.0%` (distinguished by `info_mirror_gap`, $d=+0.729, p=0.0340$).
  - `landscape` ($n=10$): `50.0%` / `30.0%` (`5-Fold` `60.0%`, led by `info_v_ncd`, $d=+0.981, p=0.0090$).
  - `spatial` ($n=10$): `30.0%` / `50.0%` (dense architectural interiors pack walls/ceilings with structural detail so `neg_space_ratio=0.0141`, even as `bloom_tonal_span` separates them cleanly at $d=-1.019, p=0.0060$).
- **Zero-Shot Craft Generalization (`n=16`)**: Without seeing any ceramic or furniture during training, **`INFO_top3` scores `16/16` (`100.0%`, Craft-vs-Control AUC `0.9563`)** and `FUSION_top3` scores `14/16` (`87.5%`, AUC `0.8969`).

## Architecture & Verification

- `FLOW v10.2.0` Specs: [`spec/design_arena.fspec`](spec/design_arena.fspec), [`spec/design_contract.fspec`](spec/design_contract.fspec), [`spec/design_mirror_step_a.fasm`](spec/design_mirror_step_a.fasm) / [`b.fasm`](spec/design_mirror_step_b.fasm)
- Pure-GPR Ring-0 & CLI: [`include/design_ring0.h`](include/design_ring0.h), [`csrc/design_ring0.c`](csrc/design_ring0.c), [`csrc/design_cli.c`](csrc/design_cli.c)
- `BLOOM` Metal 3 GPU Vision Pipeline: [`shaders/design_bloom.metal`](shaders/design_bloom.metal), [`csrc/design_bloom_gpu.mm`](csrc/design_bloom_gpu.mm) (`228.72 ms` GPU total across all `96` images on Apple M1)
- Lean 4.36.0 & Z3 Proofs: [`theory/lean/Design/DesignTheory.lean`](theory/lean/Design/DesignTheory.lean) (`8` Pure-`Init` theorems), [`proofs/design_invariants.smt2`](proofs/design_invariants.smt2)
- Corpus, Full Report & Interactive Explorer: [`docs/CORPUS_MANIFEST.json`](docs/CORPUS_MANIFEST.json), [`docs/DESIGN_STUDY.md`](docs/DESIGN_STUDY.md), [`web/index.html`](web/index.html)

```sh
make clean && make test        # Build, Pure-GPR, Z3, Lean + leanchecker, Metal GPU selftest, Auditor flow/scan
make study                     # Re-run 96-item DESIGN INFO vs BLOOM benchmark (uses cached corpus or fetches cleanly)
python3 -m http.server 8765    # Open http://localhost:8765/web/index.html for interactive explorer
```

## License

MIT License — see [LICENSE](LICENSE).
