#include "flow.h"
#include "flow_snf_ring0.h"
#include "design_flow_arena.h"
#include "design_flow_contract.h"
#include "design_flow_kernel.h"
#include "design_ring0.h"

static inline uint32_t design__abs_diff_u32(uint32_t a, uint32_t b) {
    return (a >= b) ? (a - b) : (b - a);
}

static inline uint64_t design__abs_diff_u64(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (b - a);
}

static inline uint8_t design__rgb_to_y(uint8_t r, uint8_t g, uint8_t b) {
    uint32_t y = (UINT32_C(77) * (uint32_t)r + UINT32_C(150) * (uint32_t)g +
                  UINT32_C(29) * (uint32_t)b + UINT32_C(128)) >> 8U;
    return (y > 255U) ? (uint8_t)255U : (uint8_t)y;
}

static uint32_t design__rgb_to_hue12(uint8_t r, uint8_t g, uint8_t b) {
    uint32_t ru = (uint32_t)r;
    uint32_t gu = (uint32_t)g;
    uint32_t bu = (uint32_t)b;
    uint32_t mx = (ru >= gu) ? ((ru >= bu) ? ru : bu) : ((gu >= bu) ? gu : bu);
    uint32_t mn = (ru <= gu) ? ((ru <= bu) ? ru : bu) : ((gu <= bu) ? gu : bu);
    uint32_t delta = mx - mn;
    if (delta == 0U) {
        return 0U;
    }
    if (mx == ru) {
        if (gu >= bu) {
            uint32_t d = gu - bu;
            return ((d << 1U) >= delta) ? 1U : 0U;
        }
        uint32_t d = bu - gu;
        return ((d << 1U) >= delta) ? 10U : 11U;
    }
    if (mx == gu) {
        if (bu >= ru) {
            uint32_t d = bu - ru;
            return ((d << 1U) >= delta) ? 5U : 4U;
        }
        uint32_t d = ru - bu;
        return ((d << 1U) >= delta) ? 2U : 3U;
    }
    if (ru >= gu) {
        uint32_t d = ru - gu;
        return ((d << 1U) >= delta) ? 9U : 8U;
    }
    uint32_t d = gu - ru;
    return ((d << 1U) >= delta) ? 6U : 7U;
}

uint32_t design_hilbert_d2xy(uint32_t n, uint32_t d, uint32_t *rx_out, uint32_t *ry_out) {
    uint32_t x = 0U;
    uint32_t y = 0U;
    uint32_t t = d;
    for (uint32_t s = 1U; s < n; s <<= 1U) {
        uint32_t rx = 1U & (t >> 1U);
        uint32_t ry = 1U & (t ^ rx);
        if (s == 128U) {
            /* Invoke FLOW-certified mirror-Hilbert quadrant rotation FIR kernel */
            uint64_t in[4] = {(uint64_t)x, (uint64_t)y, (uint64_t)rx, (uint64_t)ry};
            uint64_t out[2] = {0ULL, 0ULL};
            design_flow_mirror_rot(in, out);
            x = (uint32_t)(out[0] & 0xFFFFU);
            y = (uint32_t)(out[1] & 0xFFFFU);
        } else {
            if (ry == 0U) {
                if (rx == 1U) {
                    x = (s - 1U) - x;
                    y = (s - 1U) - y;
                }
                uint32_t tmp = x;
                x = y;
                y = tmp;
            }
        }
        x += s * rx;
        y += s * ry;
        t >>= 2U;
    }
    if (rx_out != NULL) {
        *rx_out = x;
    }
    if (ry_out != NULL) {
        *ry_out = y;
    }
    return 1U;
}

uint32_t design_mirror_hilbert_d2xy(uint32_t n, uint32_t d, uint32_t *rx_out, uint32_t *ry_out) {
    uint32_t x = 0U;
    uint32_t y = 0U;
    design_hilbert_d2xy(n, d, &x, &y);
    uint32_t mx = (n > 0U && x < n) ? ((n - 1U) - x) : x;
    if (rx_out != NULL) {
        *rx_out = mx;
    }
    if (ry_out != NULL) {
        *ry_out = y;
    }
    return 1U;
}

uint64_t design_fnv1a64(const void *data, uint32_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = UINT64_C(0xCBF29CE484222325);
    if (p == NULL) {
        return h;
    }
    for (uint32_t i = 0U; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

uint32_t design_isqrt_u64(uint64_t v) {
    uint64_t res = 0ULL;
    uint64_t bit = UINT64_C(1) << 62U;
    while (bit > v) {
        bit >>= 2U;
    }
    while (bit != 0ULL) {
        if (v >= res + bit) {
            v -= res + bit;
            res = (res >> 1U) + bit;
        } else {
            res >>= 1U;
        }
        bit >>= 2U;
    }
    return (res > UINT32_MAX) ? UINT32_MAX : (uint32_t)res;
}

static void design__downsample2(const uint8_t *src, uint32_t src_side, uint8_t *dst) {
    uint32_t dst_side = src_side >> 1U;
    for (uint32_t dy = 0U; dy < dst_side; ++dy) {
        uint32_t sy = dy << 1U;
        for (uint32_t dx = 0U; dx < dst_side; ++dx) {
            uint32_t sx = dx << 1U;
            uint32_t sum = (uint32_t)src[sy * src_side + sx] +
                           (uint32_t)src[sy * src_side + sx + 1U] +
                           (uint32_t)src[(sy + 1U) * src_side + sx] +
                           (uint32_t)src[(sy + 1U) * src_side + sx + 1U] + 2U;
            dst[dy * dst_side + dx] = (uint8_t)(sum >> 2U);
        }
    }
}

static void design__hilbert_pack_grid(const uint8_t *grid, uint32_t side, uint8_t *out_stream) {
    uint32_t total = side * side;
    for (uint32_t d = 0U; d < total; ++d) {
        uint32_t x = 0U;
        uint32_t y = 0U;
        design_hilbert_d2xy(side, d, &x, &y);
        out_stream[d] = grid[y * side + x];
    }
}

void design_extract_streams(const uint8_t rgb24[DESIGN_RGB24_BYTES], design_info_streams_t *out) {
    if (rgb24 == NULL || out == NULL) {
        return;
    }
    uint8_t y_grid[DESIGN_PIXELS];
    uint8_t g128[128U * 128U];
    uint8_t g64[64U * 64U];
    uint8_t g32[32U * 32U];
    uint8_t fg_grid[128U * 128U];

    for (uint32_t i = 0U; i < DESIGN_PIXELS; ++i) {
        uint8_t r = rgb24[3U * i];
        uint8_t g = rgb24[3U * i + 1U];
        uint8_t b = rgb24[3U * i + 2U];
        y_grid[i] = design__rgb_to_y(r, g, b);
    }

    /* Multi-scale Hilbert luma streams: 256, 128, 64, 32 */
    design__hilbert_pack_grid(y_grid, 256U, out->hilbert_y256);

    design__downsample2(y_grid, 256U, g128);
    design__hilbert_pack_grid(g128, 128U, out->hilbert_y128);

    design__downsample2(g128, 128U, g64);
    design__hilbert_pack_grid(g64, 64U, out->hilbert_y64);

    design__downsample2(g64, 64U, g32);
    design__hilbert_pack_grid(g32, 32U, out->hilbert_y32);

    /* Bilateral halves: left_half (x < 128) vs mirror_right_half (x >= 128 mirrored 255 - x) */
    for (uint32_t y = 0U; y < DESIGN_IMG_H; ++y) {
        for (uint32_t x = 0U; x < 128U; ++x) {
            uint32_t row_off = y * 128U + x;
            out->left_half[row_off] = y_grid[y * DESIGN_IMG_W + x];
            out->mirror_right_half[row_off] = y_grid[y * DESIGN_IMG_W + (255U - x)];
        }
    }

    /* Vertical halves: upper_half (y < 128) vs lower_half (y >= 128) */
    for (uint32_t y = 0U; y < 128U; ++y) {
        for (uint32_t x = 0U; x < DESIGN_IMG_W; ++x) {
            uint32_t off = y * DESIGN_IMG_W + x;
            out->upper_half[off] = y_grid[off];
            out->lower_half[off] = y_grid[(y + 128U) * DESIGN_IMG_W + x];
        }
    }

    /* Center 128x128 foreground crop vs 128x128 outer perimeter band */
    for (uint32_t r = 0U; r < 128U; ++r) {
        for (uint32_t c = 0U; c < 128U; ++c) {
            fg_grid[r * 128U + c] = y_grid[(64U + r) * DESIGN_IMG_W + (64U + c)];
        }
    }
    design__hilbert_pack_grid(fg_grid, 128U, out->center_fg);

    uint32_t bg_idx = 0U;
    for (uint32_t r = 0U; r < 32U; ++r) {
        for (uint32_t c = 0U; c < DESIGN_IMG_W; ++c) {
            out->surround_bg[bg_idx++] = y_grid[r * DESIGN_IMG_W + c];
        }
    }
    for (uint32_t r = 224U; r < DESIGN_IMG_H; ++r) {
        for (uint32_t c = 0U; c < DESIGN_IMG_W; ++c) {
            out->surround_bg[bg_idx++] = y_grid[r * DESIGN_IMG_W + c];
        }
    }
}

static uint32_t design__tile_sobel(const uint8_t y_grid[DESIGN_PIXELS],
                                   uint32_t x,
                                   uint32_t y,
                                   uint32_t *out_gx,
                                   uint32_t *out_gy) {
    uint32_t xm1 = (x > 0U) ? (x - 1U) : 0U;
    uint32_t xp1 = (x + 1U < DESIGN_IMG_W) ? (x + 1U) : (DESIGN_IMG_W - 1U);
    uint32_t ym1 = (y > 0U) ? (y - 1U) : 0U;
    uint32_t yp1 = (y + 1U < DESIGN_IMG_H) ? (y + 1U) : (DESIGN_IMG_H - 1U);

    uint32_t p00 = y_grid[ym1 * DESIGN_IMG_W + xm1];
    uint32_t p01 = y_grid[ym1 * DESIGN_IMG_W + x];
    uint32_t p02 = y_grid[ym1 * DESIGN_IMG_W + xp1];
    uint32_t p10 = y_grid[y * DESIGN_IMG_W + xm1];
    uint32_t p12 = y_grid[y * DESIGN_IMG_W + xp1];
    uint32_t p20 = y_grid[yp1 * DESIGN_IMG_W + xm1];
    uint32_t p21 = y_grid[yp1 * DESIGN_IMG_W + x];
    uint32_t p22 = y_grid[yp1 * DESIGN_IMG_W + xp1];

    uint32_t gx_pos = p02 + (2U * p12) + p22;
    uint32_t gx_neg = p00 + (2U * p10) + p20;
    uint32_t gy_pos = p20 + (2U * p21) + p22;
    uint32_t gy_neg = p00 + (2U * p01) + p02;

    uint32_t agx = design__abs_diff_u32(gx_pos, gx_neg);
    uint32_t agy = design__abs_diff_u32(gy_pos, gy_neg);
    *out_gx = agx;
    *out_gy = agy;
    return agx + agy;
}

static uint32_t design__log2_q16_u64(uint64_t val, uint64_t total) {
    if (val == 0ULL || total == 0ULL) {
        return 0U;
    }
    uint64_t p_q16 = flow_udivmod_u64(val << 16U, total, NULL);
    if (p_q16 == 0ULL) {
        return 0U;
    }
    uint32_t msb = 0U;
    uint64_t tmp = p_q16;
    while (tmp > 1ULL) {
        tmp >>= 1U;
        msb++;
    }
    uint32_t info_bits = (16U >= msb) ? (16U - msb) : 0U;
    return (uint32_t)(p_q16 * (uint64_t)info_bits);
}

static uint32_t design__compute_bilateral_sym(const uint8_t y_grid[DESIGN_PIXELS]) {
    uint64_t sym_diff_sum = 0ULL;
    uint64_t lum_pair_sum = 0ULL;
    for (uint32_t y = 0U; y < DESIGN_IMG_H; ++y) {
        uint32_t row = y * DESIGN_IMG_W;
        for (uint32_t x = 0U; x < 128U; ++x) {
            uint32_t yl = (uint32_t)y_grid[row + x];
            uint32_t yr = (uint32_t)y_grid[row + (255U - x)];
            sym_diff_sum += (uint64_t)design__abs_diff_u32(yl, yr);
            lum_pair_sum += (uint64_t)(yl + yr);
        }
    }
    uint64_t denom = lum_pair_sum + UINT64_C(32768);
    uint64_t asym_q16 = flow_udivmod_u64(sym_diff_sum << 16U, denom, NULL);
    if (asym_q16 >= (uint64_t)DESIGN_Q16_ONE) {
        return 0U;
    }
    return DESIGN_Q16_ONE - (uint32_t)asym_q16;
}

static uint32_t design__compute_prop_balance(const uint64_t tile_energy[DESIGN_TILES_TOTAL],
                                             uint64_t total_edge) {
    if (total_edge == 0ULL) {
        return DESIGN_Q16_ONE;
    }
    uint64_t quad[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    for (uint32_t ty = 0U; ty < DESIGN_TILES_1D; ++ty) {
        for (uint32_t tx = 0U; tx < DESIGN_TILES_1D; ++tx) {
            uint32_t qidx = ((ty >= 4U) ? 2U : 0U) + ((tx >= 4U) ? 1U : 0U);
            quad[qidx] += tile_energy[ty * DESIGN_TILES_1D + tx];
        }
    }
    uint64_t q_mean = total_edge >> 2U;
    uint64_t dev_sum = 0ULL;
    for (uint32_t k = 0U; k < 4U; ++k) {
        dev_sum += design__abs_diff_u64(quad[k], q_mean);
    }
    uint64_t defect_q16 = flow_udivmod_u64((dev_sum * UINT64_C(2)) << 16U,
                                           total_edge * UINT64_C(3),
                                           NULL);
    if (defect_q16 >= (uint64_t)DESIGN_Q16_ONE) {
        return 0U;
    }
    return DESIGN_Q16_ONE - (uint32_t)defect_q16;
}

void design_analyze_frame_q16(const uint8_t rgb24[DESIGN_RGB24_BYTES], design_metrics_q16_t *out) {
    if (rgb24 == NULL || out == NULL) {
        return;
    }
    flow_ring0_memzero(out, sizeof(*out));
    out->frame_digest64 = design_fnv1a64(rgb24, DESIGN_RGB24_BYTES);

    uint8_t y_grid[DESIGN_PIXELS];
    uint32_t hist_y[256];
    uint32_t hue_hist[DESIGN_HUE_BINS];
    for (uint32_t i = 0U; i < 256U; ++i) {
        hist_y[i] = 0U;
    }
    for (uint32_t i = 0U; i < DESIGN_HUE_BINS; ++i) {
        hue_hist[i] = 0U;
    }

    uint64_t sum_y = 0ULL;
    uint64_t sum_y2 = 0ULL;
    uint64_t sum_sat = 0ULL;
    uint64_t chroma_cnt = 0ULL;

    for (uint32_t i = 0U; i < DESIGN_PIXELS; ++i) {
        uint8_t r = rgb24[3U * i];
        uint8_t g = rgb24[3U * i + 1U];
        uint8_t b = rgb24[3U * i + 2U];
        uint8_t y = design__rgb_to_y(r, g, b);
        y_grid[i] = y;
        hist_y[y]++;
        sum_y += (uint64_t)y;
        sum_y2 += (uint64_t)y * (uint64_t)y;

        uint32_t mx = (r >= g) ? ((r >= b) ? r : b) : ((g >= b) ? g : b);
        uint32_t mn = (r <= g) ? ((r <= b) ? r : b) : ((g <= b) ? g : b);
        uint32_t sat = (mx > 0U)
                           ? (uint32_t)flow_udivmod_u64((uint64_t)(mx - mn) << 16U, (uint64_t)mx, NULL)
                           : 0U;
        sum_sat += (uint64_t)sat;
        if (sat >= 4096U) {
            uint32_t hbin = design__rgb_to_hue12(r, g, b);
            hue_hist[hbin]++;
            chroma_cnt++;
        }
    }

    /* Y mean & std in Q16 */
    uint64_t mean_y_q8 = (sum_y << 8U) >> 16U;
    uint64_t var_y_q16 = (sum_y2 > (mean_y_q8 * mean_y_q8)) ? (sum_y2 - (mean_y_q8 * mean_y_q8)) : 0ULL;
    out->y_mean_q16 = (uint32_t)(sum_y >> 8U);
    out->y_std_q16 = (uint32_t)(design_isqrt_u64(var_y_q16 << 16U) >> 8U);
    out->sat_mean_q16 = (uint32_t)(sum_sat >> 16U);

    /* Tonal span: p95 - p05 normalized to [0, 65536] */
    uint32_t cum = 0U;
    uint32_t p05 = 0U;
    uint32_t p95 = 255U;
    uint32_t got_p05 = 0U;
    for (uint32_t v = 0U; v < 256U; ++v) {
        cum += hist_y[v];
        if (got_p05 == 0U && cum >= 3277U) {
            p05 = v;
            got_p05 = 1U;
        }
        if (cum >= 62259U) {
            p95 = v;
            break;
        }
    }
    uint32_t span = (p95 >= p05) ? (p95 - p05) : 0U;
    out->tonal_span_q16 = (uint32_t)flow_udivmod_u64((uint64_t)span << 16U, 255ULL, NULL);

    /* 12-bin hue palette entropy normalized to log2(12) ~ 3.585 bits */
    if (chroma_cnt > 0ULL) {
        uint32_t h_ent = 0U;
        for (uint32_t h = 0U; h < DESIGN_HUE_BINS; ++h) {
            h_ent += design__log2_q16_u64((uint64_t)hue_hist[h], chroma_cnt);
        }
        /* Scale by 1/3.585 (~0.27894) -> * 18281 >> 16 */
        uint64_t norm_ent = ((uint64_t)h_ent * UINT64_C(18281)) >> 16U;
        out->palette_entropy_q16 = (norm_ent > DESIGN_Q16_ONE) ? DESIGN_Q16_ONE : (uint32_t)norm_ent;
    }

    /* Bilateral luma symmetry */
    out->bilateral_sym_q16 = design__compute_bilateral_sym(y_grid);

    /* 8x8 Spatial Tile Sobel Metrics + Orientation Coherence + Negative Space */
    uint64_t tile_energy[DESIGN_TILES_TOTAL];
    uint64_t total_edge = 0ULL;
    uint64_t jxx = 0ULL;
    uint64_t jyy = 0ULL;
    uint64_t jortho = 0ULL;
    uint64_t jdiag = 0ULL;
    uint32_t neg_space_tiles = 0U;

    for (uint32_t ty = 0U; ty < DESIGN_TILES_1D; ++ty) {
        for (uint32_t tx = 0U; tx < DESIGN_TILES_1D; ++tx) {
            uint64_t te = 0ULL;
            for (uint32_t py = 0U; py < DESIGN_TILE_SIDE; ++py) {
                uint32_t y = ty * DESIGN_TILE_SIDE + py;
                for (uint32_t px = 0U; px < DESIGN_TILE_SIDE; ++px) {
                    uint32_t x = tx * DESIGN_TILE_SIDE + px;
                    uint32_t agx = 0U;
                    uint32_t agy = 0U;
                    uint32_t mag = design__tile_sobel(y_grid, x, y, &agx, &agy);
                    te += (uint64_t)mag;
                    total_edge += (uint64_t)mag;
                    jxx += (uint64_t)agx * (uint64_t)agx;
                    jyy += (uint64_t)agy * (uint64_t)agy;
                    if (agx >= (agy << 1U) || agy >= (agx << 1U)) {
                        jortho += (uint64_t)mag;
                    } else {
                        jdiag += (uint64_t)mag;
                    }
                }
            }
            tile_energy[ty * DESIGN_TILES_1D + tx] = te;
            if (te < UINT64_C(16384)) {
                neg_space_tiles++;
            }
        }
    }
    out->total_edge_energy = total_edge;
    out->neg_space_ratio_q16 = neg_space_tiles << 10U;
    out->prop_balance_q16 = design__compute_prop_balance(tile_energy, total_edge);

    /* Sort tile_energy ascending (insertion sort, n=64 fixed) for Gini + Focus ratio */
    for (uint32_t i = 1U; i < DESIGN_TILES_TOTAL; ++i) {
        uint64_t key = tile_energy[i];
        uint32_t j = i;
        while (j > 0U && tile_energy[j - 1U] > key) {
            tile_energy[j] = tile_energy[j - 1U];
            j--;
        }
        tile_energy[j] = key;
    }

    if (total_edge > 0ULL) {
        uint64_t abs_pair_sum = 0ULL;
        for (uint32_t i = 0U; i < DESIGN_TILES_TOTAL; ++i) {
            for (uint32_t j = i + 1U; j < DESIGN_TILES_TOTAL; ++j) {
                abs_pair_sum += (tile_energy[j] - tile_energy[i]);
            }
        }
        out->edge_gini_q16 = (uint32_t)flow_udivmod_u64(abs_pair_sum << 16U,
                                                        (uint64_t)DESIGN_TILES_TOTAL * total_edge,
                                                        NULL);

        uint64_t bot32 = 0ULL;
        for (uint32_t i = 0U; i < 32U; ++i) {
            bot32 += tile_energy[i];
        }
        uint64_t top16 = 0ULL;
        for (uint32_t i = 48U; i < 64U; ++i) {
            top16 += tile_energy[i];
        }
        uint64_t mean_top_q8 = (top16 << 8U) >> 4U;
        uint64_t mean_bot_q8 = (bot32 << 8U) >> 5U;
        uint64_t denom = mean_bot_q8 + UINT64_C(256);
        uint64_t ratio = flow_udivmod_u64(mean_top_q8 << 16U, denom, NULL);
        out->focus_ratio_q16 = (ratio > UINT32_MAX) ? UINT32_MAX : (uint32_t)ratio;

        uint64_t jdiff = design__abs_diff_u64(jxx, jyy);
        uint64_t jsum = jxx + jyy;
        out->grad_coherence_q16 = (jsum > 0ULL) ? (uint32_t)flow_udivmod_u64(jdiff << 16U, jsum, NULL) : 0U;

        uint64_t odiff = (jortho >= jdiag) ? (jortho - jdiag) : 0ULL;
        out->ortho_align_q16 = (jortho + jdiag > 0ULL)
                                   ? (uint32_t)flow_udivmod_u64(odiff << 16U, jortho + jdiag, NULL)
                                   : 0U;
    }
}

int32_t design_fusion_score_q16(uint32_t w_info_q16,
                                uint32_t w_bloom_q16,
                                int32_t info_feat_q16,
                                int32_t bloom_feat_q16) {
    if (!flow_contract_design_fusion_guard_pre_holds(32768, 32768, 65536, 32768)) {
        return 0;
    }
    int64_t term_i = ((int64_t)w_info_q16 * (int64_t)info_feat_q16) >> 16;
    int64_t term_b = ((int64_t)w_bloom_q16 * (int64_t)bloom_feat_q16) >> 16;
    return (int32_t)(term_i + term_b);
}
