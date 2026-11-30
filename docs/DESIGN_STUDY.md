# DESIGN — 設計與工藝美學之雙引擎實證研究報告（`INFO` 演算法資訊論 × `BLOOM` Metal 3 空間建構場）

> **核心問題**：跨足 **建築（Architecture）**、**時裝（Fashion）**、**室內空間（Spatial Interiors）** 與 **景觀園林（Landscape Aesthetics）** 四大設計領域時，「精選設計與工藝」相較於「日常未策展環境（巷弄、賣場走道、雜亂室內、街景）」究竟展現何種可量測的物理與資訊結構差異？純演算法壓縮（`INFO`）與 Metal 3 GPU 幾何光學場（`BLOOM`）各自能捕捉哪些維度，又能否零樣本遷移至未曾訓練過的 **陶瓷與工業設計器物（Ceramic & Industrial Craft）**？

**實證核心結論（$n=80$ 主語料：40 件四大支柱精選設計 vs. 40 張去重日常對照組 ＋ $n=16$ 零樣本工藝留出集；全部去 EXIF 並以 Lanczos 正規化為 `256×256` 原生像素）**：
- **整體單引擎對比：`BLOOM` 優於 `INFO`**——Metal 3 GPU 空間建構特徵在 `BLOOM_all`（10 特徵）取得 **`LOOCV AUC = 0.6963`（Acc `60.0%`）**、精簡版 `BLOOM_top3` 取得 **`5-Fold AUC = 0.7087`（LOOCV Acc `65.0%` / AUC `0.6900`）**；而全特徵 `INFO_all`（11 特徵）為 `LOOCV AUC = 0.5713`（Acc `53.8%`）、`INFO_top3` 為 `5-Fold AUC = 0.6238`（LOOCV AUC `0.5994`）。
- **精簡融合（`FUSION_top3`, 6 特徵）達成最高 5-Fold 分類準確率（`66.2%`, `AUC = 0.7013`）**：相較高維全特徵 `FUSION_all`（21 特徵，`LOOCV Acc = 60.0% / AUC = 0.6687`），`FUSION_top3` 避免小樣本維度過擬合，且同時整合 `BLOOM` 的動態跨距／留白／焦點集中與 `INFO` 的多尺度可壓縮熵。
- **四大設計支柱的結構分歧（誠實領域剖面）**：
  - **時裝（`fashion`, $n=10$）**：可分離性最強——`INFO_all` 達 `100.0%` LOOCV 召回、`BLOOM_all` 達 `90.0%`、`FUSION_top3` 達 **`100.0%`**（`bloom_neg_space_ratio` $d=+3.854, p=0.0005$；`bloom_focus_ratio` $d=+3.825, p=0.0005$；`info_bpb_256` $d=-3.236, p=0.0005$）。
  - **建築（`architecture`, $n=10$）**：`BLOOM_all` 與 `FUSION_all` 均達 `60.0%` LOOCV 召回，並出現設計領域獨有的 **`info_mirror_gap` 雙側鏡像優於垂直對稱落差**（`0.0077` vs `0.0032`, $d=+0.729, p=0.0340$）。
  - **景觀園林（`landscape`, $n=10$）**：`FUSION_all` 在 5-Fold 達 `60.0%`（LOOCV `50.0%`），主要由垂直對比 `info_v_ncd`（$d=+0.981, p=0.0090$）、前景背景轉換距離 `info_ncd_fg_bg`（$d=+0.835, p=0.0250$）與色彩飽和度 `bloom_mean_sat`（$d=+0.797, p=0.0290$）區隔。
  - **室內空間（`spatial`, $n=10$）**：全球線性邊界最困難的支柱（`FUSION_top3` `50.0%`、`BLOOM_all` `30.0%`、`INFO_all` `0.0%`）。原因在於歷史圖書館、修道院大廳與書房牆面／天花板佈滿書架與拱頂紋理，使 `bloom_neg_space_ratio` 低於日常對照（`0.0141` vs `0.0621`），儘管其 **`bloom_tonal_span` 節制度依然極顯著**（`0.5169` vs `0.6568`, $d=-1.019, p=0.0060$）。
- **零樣本跨領域遷移（`n=16` 陶瓷與工業設計器物：8 件大都會館藏瓷瓶 ＋ 8 件家具椅器）**：模型訓練階段完全未見過任何陶瓷或椅子，卻能直接將其識別為精選設計側——**`INFO_top3` 取得 `100.0%`（`16/16`）命中率與 `0.9563` Craft-vs-Control AUC（`mean_p = 0.7600`）**，`FUSION_top3` 取得 **`87.5%`（`14/16`, `AUC = 0.8969`, `mean_p = 0.7313`）**，`BLOOM_top3` 取得 **`87.5%`（`14/16`, `AUC = 0.8906`）**。

---

## 1. 實驗設計與防作弊規範（Zero Metadata Leakage）

1. **多支柱嚴格去重語料（[`docs/CORPUS_MANIFEST.json`](CORPUS_MANIFEST.json), `artist_dedup = True`, `total = 96`）**：
   - **精選設計與工藝組（`design`, `label = 1`, $n=40$）**：
     - `architecture`（$n=10$）：Wikimedia Commons `Featured pictures of architecture / buildings / bridges / palaces`。
     - `fashion`（$n=10$）：大都會藝術博物館（Met Museum Open Access API `departmentId=8` 1750–1920 典藏禮服 `primaryImageSmall`）。
     - `spatial`（$n=10$）：Wikimedia Commons `Featured pictures of building interiors / ceilings / libraries`。
     - `landscape`（$n=10$）：Wikimedia Commons `Featured pictures of gardens / Japanese gardens`。
   - **日常未策展對照組（`control`, `label = 0`, $n=40$）**：Wikimedia Commons `Alleys`、`Supermarket aisles`、`Clutter`、`Cluttered interiors` 與日常街景／雜亂桌面搜尋結果（每位作者／上傳者至多取 1 張）。
   - **零樣本工藝留出集（`zeroshot_craft`, `label = -1`, $n=16$）**：Met Museum `departmentId=6` 瓷器花瓶（`ceramic_craft`, $n=8$）與 `departmentId=12` 典藏椅器（`industrial_craft`, $n=8$）。
2. **無中繼資料洩漏前處理（[`experiments/fetch_design_corpus.py`](../experiments/fetch_design_corpus.py)）**：
   - 全部 96 張影像以 `ffmpeg -vf scale=256:256:force_original_aspect_ratio=increase:flags=lanczos,crop=256:256 -map_metadata -1` 去除 EXIF/ICC 中繼資料，輸出嚴格定長的 `196,608 B` `.rgb24` 與 `262,144 B` `.rgba8`。
3. **雙引擎架構**：
   - **`INFO` 演算法引擎（11 特徵）**：由 Pure-GPR Ring-0 CLI（[`csrc/design_cli.c`](../csrc/design_cli.c) `extract`）輸出 10 個二進位串流，再以 `../INFO/build/info` 計算 `info_bpb_{32,64,128,256}`、`info_scale_gap`（`bpb_256 - bpb_32`）、`info_fg_bg_gap`、`info_ncd_fg_bg`、`info_mirror_ncd`（左半 vs 水平鏡像右半之 NCD）、`info_v_ncd`（上半 vs 下半之 NCD）、`info_causal_v`（`causal-mdl(lower_half, upper_half)`）與 `info_mirror_gap`（`info_v_ncd - info_mirror_ncd`）。
   - **`BLOOM` Metal 3 GPU 引擎（10 特徵）**：由 [`shaders/design_bloom.metal`](../shaders/design_bloom.metal) 與 [`csrc/design_bloom_gpu.mm`](../csrc/design_bloom_gpu.mm) 在 **Apple M1 GPU** 上執行（96 張批次 GPU 總耗時僅 **`228.72 ms`**），萃取 `bloom_bilateral_sym`、`bloom_ortho_align`、`bloom_grad_coherence`、`bloom_prop_balance`、`bloom_neg_space_ratio`、`bloom_edge_gini`、`bloom_focus_ratio`、`bloom_palette_entropy`、`bloom_tonal_span`、`bloom_mean_sat`。

---

## 2. 消融對照記分板（Strict LOOCV & Stratified 5-Fold CV, $n=80$）

| 模型 | 特徵數 | LOOCV 準確率 | LOOCV ROC-AUC | 5-Fold 準確率 | 5-Fold ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `INFO_all` | 11 | `53.8%` | `0.5713` | `52.5%` | `0.5737` |
| `INFO_top3` | 3 | `57.5%` | `0.5994` | `61.3%` | `0.6238` |
| `BLOOM_all` (Apple M1 GPU) | 10 | `60.0%` | **`0.6963`** | `62.5%` | `0.6806` |
| `BLOOM_top3` (Apple M1 GPU) | 3 | **`65.0%`** | `0.6900` | `63.7%` | **`0.7087`** |
| `FUSION_all` (`INFO ⊕ BLOOM`) | 21 | `60.0%` | `0.6687` | `61.3%` | `0.6694` |
| **`FUSION_top3` (`Top-3 INFO + Top-3 BLOOM`)** | **6** | `63.7%` | `0.6706` | **`66.2%`** | `0.7013` |

> Top-3 特徵組合（依 $|d|$ 排序）：`INFO_top3 = [info_bpb_128, info_bpb_64, info_bpb_256]`；`BLOOM_top3 = [bloom_tonal_span, bloom_neg_space_ratio, bloom_focus_ratio]`。

---

## 3. 全特徵統計分離力排行（Design $n=40$ vs. Control $n=40$, 2,000 次置換檢定）

| 排名 | 引擎 | 特徵 | Design ($n=40$) | Control ($n=40$) | Cohen's $d$ | ROC-AUC | $p$ 值 | 方向 |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `BLOOM` | `bloom_tonal_span` | `0.5618±0.1231` | `0.6568±0.1430` | `-0.703` | `0.6794` | `0.0025` | **Control > Design** |
| 2 | `BLOOM` | `bloom_neg_space_ratio` | `0.1727±0.1966` | `0.0621±0.1071` | `+0.689` | `0.6050` | `0.0045` | **Design > Control** |
| 3 | `BLOOM` | `bloom_focus_ratio` | `5.5971±5.0403` | `2.9894±2.2845` | `+0.658` | `0.6075` | `0.0045` | **Design > Control** |
| 4 | `INFO` | `info_bpb_128` | `5.4402±1.1060` | `6.0369±0.6761` | `-0.643` | `0.6381` | `0.0040` | **Control > Design** |
| 5 | `BLOOM` | `bloom_bilateral_sym` | `0.7557±0.0748` | `0.7143±0.0515` | `+0.637` | `0.6431` | `0.0080` | **Design > Control** |
| 6 | `INFO` | `info_bpb_64` | `5.9326±0.8857` | `6.4163±0.6319` | `-0.621` | `0.6544` | `0.0060` | **Control > Design** |
| 7 | `INFO` | `info_bpb_256` | `5.1319±1.2047` | `5.7238±0.7076` | `-0.592` | `0.6206` | `0.0075` | **Control > Design** |
| 8 | `BLOOM` | `bloom_edge_gini` | `0.3386±0.1516` | `0.2662±0.0900` | `+0.574` | `0.5962` | `0.0130` | **Design > Control** |
| 9 | `INFO` | `info_bpb_32` | `6.5134±0.5740` | `6.8267±0.5045` | `-0.573` | `0.6675` | `0.0145` | **Control > Design** |
| 10 | `BLOOM` | `bloom_prop_balance` | `0.8430±0.1063` | `0.8886±0.0659` | `-0.509` | `0.6188` | `0.0260` | **Control > Design** |
| 11 | `BLOOM` | `bloom_palette_entropy` | `1.7663±0.6061` | `2.0390±0.6212` | `-0.439` | `0.6462` | `0.0550` | Control > Design |
| 12 | `INFO` | `info_scale_gap` | `-1.3815±0.7615` | `-1.1029±0.4644` | `-0.436` | `0.5744` | `0.0585` | Control > Design |
| 13 | `INFO` | `info_fg_bg_gap` | `0.8003±0.7380` | `0.5461±0.9340` | `+0.298` | `0.5600` | `0.1694` | Design > Control |
| 14 | `BLOOM` | `bloom_ortho_align` | `0.3386±0.1179` | `0.3074±0.1042` | `+0.277` | `0.5650` | `0.2269` | Design > Control |
| 15 | `INFO` | `info_mirror_gap` | `0.0053±0.0090` | `0.0032±0.0052` | `+0.276` | `0.5819` | `0.2424` | Design > Control |
| 16 | `BLOOM` | `bloom_grad_coherence` | `0.3014±0.2172` | `0.2498±0.1633` | `+0.265` | `0.5581` | `0.2319` | Design > Control |
| 17 | `BLOOM` | `bloom_mean_sat` | `0.3232±0.1732` | `0.2837±0.1571` | `+0.236` | `0.5563` | `0.2929` | Design > Control |
| 18 | `INFO` | `info_ncd_fg_bg` | `0.9838±0.0063` | `0.9822±0.0074` | `+0.232` | `0.5769` | `0.3248` | Design > Control |
| 19 | `INFO` | `info_v_ncd` | `0.9831±0.0066` | `0.9822±0.0083` | `+0.125` | `0.5231` | `0.6037` | Design > Control |
| 20 | `INFO` | `info_mirror_ncd` | `0.9778±0.0089` | `0.9789±0.0097` | `-0.117` | `0.5450` | `0.6352` | Control > Design |
| 21 | `INFO` | `info_causal_v` | `-0.0001±0.0011` | `0.0001±0.0011` | `-0.116` | `0.5416` | `0.6252` | Control > Design |

### 核心物理解讀
1. **為什麼設計作品同時具有「高節制留白 + 低全圖熵 + 高雙側對稱」？**
   - 與雜亂街景與超商貨架相比，精選設計把視覺預算集中在少數關鍵邊緣（`bloom_edge_gini = 0.3386` vs `0.2662`, $p=0.0130$；`bloom_focus_ratio = 5.5971` vs `2.9894`, $p=0.0045$），留下近 2.8 倍的平靜負空間（`bloom_neg_space_ratio = 0.1727` vs `0.0621`, $p=0.0045$），並壓低全圖尺度下的演算法資訊密度（`info_bpb_128 = 5.4402` vs `6.0369` bpb, $p=0.0040$）。
2. **為什麼日常對照組的 `bloom_prop_balance`（四象限能量均衡）反而顯著高於設計（$p=0.0260$）？**
   - 巷弄牆面與賣場雙側貨架把高頻雜訊平均撒滿左上、右上、左下、右下四個象限（`0.8886`），形成「無重心均勻填滿」；精選設計則經常刻意運用上下不對稱或單側焦點留白（`0.8430`）。

---

## 4. 四大設計支柱解剖（Per-Pillar LOOCV 準確率與特徵剖面）

| 設計支柱 ($n=10$) | `INFO_all` | `BLOOM_all` | `FUSION_all` | `FUSION_top3` | `5-Fold` (`FUSION_all`) | 平均融合機率 | 最顯著對比對照組指標（Top-2） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`fashion`**（時裝工藝） | `100.0%` | `90.0%` | `90.0%` | **`100.0%`** | `90.0%` | `0.8096` | `bloom_neg_space_ratio` ($d=+3.854, p=0.0005$), `bloom_focus_ratio` ($d=+3.825, p=0.0005$) |
| **`architecture`**（建築） | `40.0%` | **`60.0%`** | **`60.0%`** | `50.0%` | `60.0%` | `0.5444` | `bloom_prop_balance` ($d=-0.769, p=0.0245$), `info_mirror_gap` ($d=+0.729, p=0.0340$) |
| **`landscape`**（景觀園林） | `50.0%` | `40.0%` | `50.0%` | `30.0%` | **`60.0%`** | `0.5127` | `info_v_ncd` ($d=+0.981, p=0.0090$), `info_ncd_fg_bg` ($d=+0.835, p=0.0250$) |
| **`spatial`**（室內空間） | `0.0%` | `30.0%` | `30.0%` | **`50.0%`** | `30.0%` | `0.4372` | `bloom_tonal_span` ($d=-1.019, p=0.0060$), `bloom_palette_entropy` ($d=-0.644, p=0.0695$) |

- **跨支柱反例與限制**：`arch_02`（Antwerp Central Station 滿框穹頂細節，$p=0.0345$）、`landscape_04`（The Sky Garden，$p=0.1375$）與繁複館藏室內 `spatial_08` / `spatial_03` / `spatial_02` 因畫面塞滿建築雕飾且 `neg_space_ratio` 接近 `0`，在與「時裝剪裁」共享單一線性超平面時被低估；相對地，長廊透視乾淨的 `ctrl_08`（`Airport Alley.jpg`, `neg_space_ratio=0.469`, $p=0.9629$）因偶然具有極高對稱留白而被誤判為設計。這證明**單一全域線性超平面難以同時兼顧「高留白物體設計」與「高密度全視野建築室內」**。

---

## 5. 零樣本工藝遷移驗證（Ceramic & Industrial Craft, $n=16$）

將僅在「四大設計支柱 ($n=40$) vs. 日常對照組 ($n=40$)」上訓練的邏輯迴歸模型，直接零樣本預測 **16 件未見過的館藏陶瓷花瓶（$n=8$）與工業家具椅器（$n=8$）**：

| 模型特徵集 | 總命中數 ($n=16$) | 總命中率 ($\ge 0.5$) | 陶瓷花瓶 ($n=8$) | 工業椅器 ($n=8$) | 平均輸出機率 | Craft vs. Control AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`INFO_top3`** (`bpb_128,64,256`) | **`16 / 16`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.7600`** | **`0.9563`** |
| `FUSION_top3` | `14 / 16` | `87.5%` | `100.0%` | `75.0%` | `0.7313` | `0.8969` |
| `BLOOM_top3` | `14 / 16` | `87.5%` | `100.0%` | `75.0%` | `0.7238` | `0.8906` |
| `INFO_all` | `14 / 16` | `87.5%` | `75.0%` | `100.0%` | `0.7138` | `0.8016` |
| `BLOOM_all` | `13 / 16` | `81.2%` | `87.5%` | `75.0%` | `0.6963` | `0.8125` |
| `FUSION_all` | `12 / 16` | `75.0%` | `75.0%` | `75.0%` | `0.6839` | `0.7516` |

- **最強工藝分離指標（Craft vs. Control, $p=0.0005$）**：`info_scale_gap`（`-2.6886` vs `-1.1029`, $d=-3.510$, $\text{AUC}=0.9984$）、`info_bpb_256`（`3.3752` vs `5.7238`, $d=-3.423$, $\text{AUC}=0.9859$）、`bloom_neg_space_ratio`（`0.4062` vs `0.0621`, $d=+3.074$, $\text{AUC}=0.9594$）與 `bloom_edge_gini`（`0.4957` vs `0.2662`, $d=+2.716$, $\text{AUC}=0.9484$）。

---

## 6. 形式化驗證與稽核狀態

- **`FLOW v10.2.0`**：[`spec/design_arena.fspec`](../spec/design_arena.fspec)（64B `design_work_cell_t`, schema hash `0x005E76661402B68B`）、[`spec/design_contract.fspec`](../spec/design_contract.fspec)（`design_fusion_guard`, hash `0x64338B49923A120B`）、[`spec/design_mirror_step_{a,b}.fasm`](../spec/design_mirror_step_a.fasm)（FIR2 + Z3 `unsat` 等價證明）。
- **Pure-GPR Ring-0（[`csrc/design_ring0.c`](../csrc/design_ring0.c)）**：`509` LOC、零 libc 標頭、`0` undef / `0` FPU / SIMD / div / indirect-branch；Mirror-Hilbert `65536/65536` 雙射測試通過（`DESIGN_SELFTEST_PASS`）。
- **Metal 3 GPU（[`shaders/design_bloom.metal`](../shaders/design_bloom.metal)）**：`max_tg = 1024`，`DESIGN_BLOOM_METAL_SELFTEST_PASS`（`arch_sym=0.9920 vs noise=0.8849`, `arch_gini=0.5219 vs noise=0.0750`），`GPU-SHADER-WARPDRF` 0 bank vetos。
- **Lean 4.36.0 & Z3**：[`theory/lean/Design/DesignTheory.lean`](../theory/lean/Design/DesignTheory.lean)（`8` Pure-`Init` 定理、`0 sorry / 0 axiom`、`leanchecker` PASS）＋ [`proofs/design_invariants.smt2`](../proofs/design_invariants.smt2)（`Z3_ALL_PROOFS_PASS`）。

---

## 7. DESIGN v2.0 降摩擦實戰引擎與實證驗證

針對第 4 節指出的「單一全域線性超平面難以兼顧高留白物體設計與高密度全視野空間」之限制，DESIGN v2.0 將雙引擎管線升級為**分支柱結構評分、8×8 空間摩擦熱圖、A/B 改版差分、材質相容偵測、風格契約 Linter 與 100% 離線本地 Studio**（完整驗證報告見 [`build/design_v2_eval.json`](../build/design_v2_eval.json)，`make v2-test` 總耗時 `16.41 s`，`all_passed = true`）。

### 7.1 Metal 3 GPU 8×8 局部張量地圖與一致性驗證
- [`shaders/design_bloom.metal`](../shaders/design_bloom.metal) 與 [`csrc/design_bloom_gpu.mm`](../csrc/design_bloom_gpu.mm) 在既有 14 項全域統計上擴充 `--single` 與 `--maps` 模式，對每張 `256×256` 影像同步輸出 `tile_energy`（64）、`tile_sym_err`（64）、`tile_lum`（64）、`tile_sat`（64）、`palette_hist`（12）與 `quadrant_mass`（4）。
- 在 **Apple M1** 上對全語料 `96` 張影像執行 `--batch --maps` 總 GPU 耗時為 **`263.0308 ms`**（`263.03 ms`），與 v1.0 基準特徵數值最大誤差 `maps_parity_max_delta = 0.0`。

### 7.2 分支柱校準模型 vs. v1.0 全域超平面（嚴格 In-Fold 交叉驗證，$n=80$ + 零樣本工藝 $n=16$）
[`tools/style_profiles.json`](../tools/style_profiles.json) 為 `architecture`、`fashion`、`spatial`、`landscape`、`craft` 建立各自的風格走廊與混合分支柱分類器（`alpha_pillar = 0.6`、`alpha_rbf = 0.2`、`alpha_global = 0.2`）。在嚴格折內（in-fold）交叉驗證下：

| 支柱 / 整體指標 | v1.0 `FUSION_all` (LOOCV) | v1.0 `FUSION_top3` (LOOCV) | v2.0 分支柱 LOOCV | v2.0 分支柱 5-Fold | 相較 v1.0 `FUSION_all` 變化 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`fashion`** ($n=10$) | `90.0%` | `100.0%` | **`100.0%`** | **`100.0%`** | **`+10.0 pp`** |
| **`architecture`** ($n=10$) | `60.0%` | `50.0%` | **`70.0%`** | **`80.0%`** | **`+10.0 pp`** |
| **`spatial`** ($n=10$) | `30.0%` | `50.0%` | **`70.0%`** | **`60.0%`** | **`+40.0 pp`** |
| **`landscape`** ($n=10$) | `50.0%` | `30.0%` | **`70.0%`** | **`80.0%`** | **`+20.0 pp`** |
| **四大支柱平均召回率** | `57.5%` | — | **`77.5%`** | **`80.0%`** | **`+20.0 pp` (LOOCV)** |
| **整體 80 樣本準確率 / AUC** | `60.0%` (`0.6687`) | — | **`65.0%`** (`0.6519`) | `60.0%` (`0.6381`) | LOOCV Acc **`+5.0 pp`**（Ctrl Spec `52.5%`） |

- **零樣本工藝遷移保留（$n=16$）**：未見過的館藏陶瓷與工業椅器在 v2.0 下維持 **`14 / 16`（`87.5%`, `AUC = 0.8156`）** 命中率，其中陶瓷花瓶 **`100.0%`**、工業椅器 **`75.0%`**。

### 7.3 實戰降摩擦功能與端對端實測數據（[`tools/test_v2_suite.py`](../tools/test_v2_suite.py)）
1. **A/B 改版差分（`diff`）**：將雜亂對照圖 `ctrl_01_before.png` 經局部裁切與降噪為 `ctrl_01_clean_after.png` 後，評分由 `37.94` 提升至 `52.62`（**`+14.68`**），平均 `8×8` 視覺摩擦由 `0.6342` 降至 `0.4995`（**`-0.1347`**），呈現 `33` 格改善、`24` 格退步，判定為 **`IMPROVED`**。
2. **材質與語境相容性（`compat`）**：以 `fashion_01.rgba8`（`context_palette_entropy = 1.3636`）作為參考語境進行成對檢驗：
   - 搭配 `craft_b_02.rgba8`（`candidate_palette_entropy = 0.9529`）：判定 **`HARMONIOUS`**（`compat_score = 72.64`, `clash_index = 0.4919`, `ncd = 0.99093`, `composite_palette_entropy = 1.5241`, `delta_palette_entropy = +0.1605`, `palette_js_divergence = 0.3659`, `tonal_contrast_sep = 0.0238`, `texture_freq_mismatch = 0.1953`, `edge_density_mismatch = 0.2419`）。
   - 搭配 `ctrl_10.rgba8`（`candidate_palette_entropy = 1.929`）：判定 **`PATTERN_CLASH`**（`compat_score = 39.01`, `clash_index = 1.4484`, `ncd = 0.99579`, `composite_palette_entropy = 2.0077`, `delta_palette_entropy = +0.6440`, `palette_js_divergence = 0.3614`, `tonal_contrast_sep = 0.3233`, `texture_freq_mismatch = 3.0740`, `edge_density_mismatch = 0.3482`）。
3. **批次排序與決定性風格 Linter（`rank` & `lint`）**：
   - JPG 影像正規化評分 `fashion_01.jpg = 80.07`，批次排序第一名為 `fashion_01.jpg`（`80.07`），末位為 `ctrl_01.png`（`37.94`）。
   - `lint --style nordic-minimal` 對 `fashion_01.rgba8` 回傳退出碼 **`0`**（`5/5` 全數通過）；對 `ctrl_01.rgba8` 回傳退出碼 **`2`**（`2/5` 通過，違規指標：`bloom_neg_space_ratio`、`bloom_palette_entropy`、`bloom_tonal_span`）。
4. **100% 離線本地 Studio HTTP 往返驗證（`studio`）**：驗證全部 6 條端點（`GET /api/profiles`、`GET /api/study`、`POST /api/critique`、`POST /api/diff`、`POST /api/compat`、`POST /api/lint`）皆正常回應（`critique_pillar = fashion`, `critique_score = 78.47`, `diff_verdict = IMPROVED`, `compat_verdict = HARMONIOUS`, `lint_passed = true`）。
5. **v2.0 擴充形式化驗證**：新增 [`spec/design_style_contract.fspec`](../spec/design_style_contract.fspec)（`design_style_corridor`）、[`theory/lean/Design/DesignTheory.lean`](../theory/lean/Design/DesignTheory.lean) 擴充至 **`12` 條 Pure-`Init` 定理**（含 `corridor_zero_friction_iff_inside`、`diff_improvement_strict_decrease`、`compat_palette_support_monotone`、`pillar_specialization_refines_global`），以及 [`proofs/design_invariants.smt2`](../proofs/design_invariants.smt2) 擴充至 **`8` 項 Z3 QF_BV 檢驗**。
