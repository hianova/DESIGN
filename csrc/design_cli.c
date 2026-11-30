#include "design_ring0.h"
#include "design_flow_arena.h"
#include "design_flow_kernel.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t g_img_buf[DESIGN_RGB24_BYTES];
static uint8_t g_seen_hilbert[DESIGN_PIXELS];
static uint8_t g_seen_mirror[DESIGN_PIXELS];
static design_info_streams_t g_streams;

static int write_bin(const char *dir, const char *name, const uint8_t *buf, size_t len) {
    char path[512];
    int n = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (n <= 0 || (size_t)n >= sizeof(path)) {
        return 1;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        return 1;
    }
    size_t w = fwrite(buf, 1U, len, fp);
    int rc = fclose(fp);
    return (w == len && rc == 0) ? 0 : 1;
}

static int cmd_selftest(void) {
    /* 1. Exhaustive FIR mirror-Hilbert 65536/65536 kernel & 256x256 bijectivity */
    for (uint32_t ry = 0U; ry < 2U; ++ry) {
        for (uint32_t rx = 0U; rx < 2U; ++rx) {
            for (uint32_t y = 0U; y < 128U; ++y) {
                for (uint32_t x = 0U; x < 128U; ++x) {
                    uint64_t in[4] = {(uint64_t)x, (uint64_t)y, (uint64_t)rx, (uint64_t)ry};
                    uint64_t out[2] = {0ULL, 0ULL};
                    design_flow_mirror_rot(in, out);
                    uint32_t exp_x = (ry == 1U) ? x : ((rx == 1U) ? (y ^ 127U) : y);
                    uint32_t exp_y = (ry == 1U) ? y : ((rx == 1U) ? (x ^ 127U) : x);
                    if ((uint32_t)out[0] != exp_x || (uint32_t)out[1] != exp_y) {
                        fprintf(stderr, "FAIL test1a FIR mirror_rot (%u,%u,%u,%u)\n", x, y, rx, ry);
                        return 1;
                    }
                }
            }
        }
    }

    memset(g_seen_hilbert, 0, sizeof(g_seen_hilbert));
    memset(g_seen_mirror, 0, sizeof(g_seen_mirror));
    for (uint32_t d = 0U; d < DESIGN_PIXELS; ++d) {
        uint32_t x = 0U, y = 0U;
        uint32_t mx = 0U, my = 0U;
        design_hilbert_d2xy(DESIGN_IMG_W, d, &x, &y);
        design_mirror_hilbert_d2xy(DESIGN_IMG_W, d, &mx, &my);
        if (x >= DESIGN_IMG_W || y >= DESIGN_IMG_H || g_seen_hilbert[y * DESIGN_IMG_W + x] != 0U) {
            fprintf(stderr, "FAIL test1b hilbert bijection d=%u (%u,%u)\n", d, x, y);
            return 1;
        }
        if (mx >= DESIGN_IMG_W || my >= DESIGN_IMG_H || g_seen_mirror[my * DESIGN_IMG_W + mx] != 0U) {
            fprintf(stderr, "FAIL test1c mirror-hilbert bijection d=%u (%u,%u)\n", d, mx, my);
            return 1;
        }
        g_seen_hilbert[y * DESIGN_IMG_W + x] = 1U;
        g_seen_mirror[my * DESIGN_IMG_W + mx] = 1U;
    }

    /* 2. Synthetic archetype separation: Flat vs Uniform Noise vs Symmetric Architectural Colonnade */
    design_metrics_q16_t m_flat, m_noise, m_arch;

    /* Flat gradient */
    for (uint32_t y = 0U; y < 256U; ++y) {
        for (uint32_t x = 0U; x < 256U; ++x) {
            uint32_t idx = (y * 256U + x) * 3U;
            uint8_t v = (uint8_t)((x + y) >> 1U);
            g_img_buf[idx] = v;
            g_img_buf[idx + 1U] = v;
            g_img_buf[idx + 2U] = v;
        }
    }
    design_analyze_frame_q16(g_img_buf, &m_flat);

    /* Uniform pseudo-random noise */
    uint64_t rng = UINT64_C(0x9E3779B97F4A7C15);
    for (uint32_t i = 0U; i < DESIGN_RGB24_BYTES; ++i) {
        rng ^= rng >> 12U;
        rng ^= rng << 25U;
        rng ^= rng >> 27U;
        uint64_t v = rng * UINT64_C(0x2545F4914F6CDD1D);
        g_img_buf[i] = (uint8_t)(v >> 56U);
    }
    design_analyze_frame_q16(g_img_buf, &m_noise);

    /* Symmetric architectural colonnade / balanced negative space */
    for (uint32_t y = 0U; y < 256U; ++y) {
        for (uint32_t x = 0U; x < 256U; ++x) {
            uint32_t idx = (y * 256U + x) * 3U;
            uint32_t sx = (x < 128U) ? x : (255U - x);
            uint8_t r = 28U;
            uint8_t g = 30U;
            uint8_t b = 34U;
            /* Central arched portal + symmetric flanking pillars in [64..191] band */
            if (y >= 48U && y < 208U && sx >= 48U && sx < 128U) {
                if ((sx >= 56U && sx < 72U) || (sx >= 96U && sx < 112U) || (y < 64U && sx >= 56U)) {
                    r = 228U;
                    g = 216U;
                    b = 196U;
                }
            }
            g_img_buf[idx] = r;
            g_img_buf[idx + 1U] = g;
            g_img_buf[idx + 2U] = b;
        }
    }
    design_analyze_frame_q16(g_img_buf, &m_arch);

    if (sizeof(design_work_cell_t) != 64U) {
        fprintf(stderr, "FAIL test2 arena struct size=%zu\n", sizeof(design_work_cell_t));
        return 1;
    }
    if (m_arch.edge_gini_q16 <= m_noise.edge_gini_q16 ||
        m_arch.bilateral_sym_q16 <= m_noise.bilateral_sym_q16 ||
        m_arch.focus_ratio_q16 <= m_noise.focus_ratio_q16 ||
        m_flat.tonal_span_q16 == 0U) {
        fprintf(stderr, "FAIL test3 separation arch_gini=%u noise_gini=%u arch_sym=%u noise_sym=%u\n",
                m_arch.edge_gini_q16, m_noise.edge_gini_q16,
                m_arch.bilateral_sym_q16, m_noise.bilateral_sym_q16);
        return 1;
    }

    if (design_fusion_score_q16(32768U, 32768U, 65536, 65536) != 65536) {
        fprintf(stderr, "FAIL test4 fusion score\n");
        return 1;
    }

    printf("DESIGN_SELFTEST_PASS (FIR mirror-Hilbert 65536/65536 + Gini arch=%.3f vs noise=%.3f + Sym %.3f vs %.3f)\n",
           (double)m_arch.edge_gini_q16 / 65536.0, (double)m_noise.edge_gini_q16 / 65536.0,
           (double)m_arch.bilateral_sym_q16 / 65536.0, (double)m_noise.bilateral_sym_q16 / 65536.0);
    return 0;
}

static int cmd_extract(const char *in_rgb, const char *out_dir, const char *out_json) {
    FILE *fp = fopen(in_rgb, "rb");
    if (!fp) {
        fprintf(stderr, "Cannot open %s\n", in_rgb);
        return 1;
    }
    size_t n = fread(g_img_buf, 1U, DESIGN_RGB24_BYTES, fp);
    fclose(fp);
    if (n != DESIGN_RGB24_BYTES) {
        fprintf(stderr, "Expected %u bytes in %s, got %zu\n", DESIGN_RGB24_BYTES, in_rgb, n);
        return 1;
    }

    design_metrics_q16_t m;
    design_analyze_frame_q16(g_img_buf, &m);
    design_extract_streams(g_img_buf, &g_streams);

    if (write_bin(out_dir, "hilbert_y32.bin", g_streams.hilbert_y32, sizeof(g_streams.hilbert_y32)) != 0 ||
        write_bin(out_dir, "hilbert_y64.bin", g_streams.hilbert_y64, sizeof(g_streams.hilbert_y64)) != 0 ||
        write_bin(out_dir, "hilbert_y128.bin", g_streams.hilbert_y128, sizeof(g_streams.hilbert_y128)) != 0 ||
        write_bin(out_dir, "hilbert_y256.bin", g_streams.hilbert_y256, sizeof(g_streams.hilbert_y256)) != 0 ||
        write_bin(out_dir, "left_half.bin", g_streams.left_half, sizeof(g_streams.left_half)) != 0 ||
        write_bin(out_dir, "mirror_right_half.bin", g_streams.mirror_right_half, sizeof(g_streams.mirror_right_half)) != 0 ||
        write_bin(out_dir, "upper_half.bin", g_streams.upper_half, sizeof(g_streams.upper_half)) != 0 ||
        write_bin(out_dir, "lower_half.bin", g_streams.lower_half, sizeof(g_streams.lower_half)) != 0 ||
        write_bin(out_dir, "center_fg.bin", g_streams.center_fg, sizeof(g_streams.center_fg)) != 0 ||
        write_bin(out_dir, "surround_bg.bin", g_streams.surround_bg, sizeof(g_streams.surround_bg)) != 0) {
        fprintf(stderr, "Failed writing stream bins to %s\n", out_dir);
        return 1;
    }

    FILE *jf = fopen(out_json, "w");
    if (!jf) {
        fprintf(stderr, "Cannot open %s\n", out_json);
        return 1;
    }
    fprintf(jf,
            "{\n"
            "  \"bilateral_sym_q16\": %u,\n"
            "  \"ortho_align_q16\": %u,\n"
            "  \"grad_coherence_q16\": %u,\n"
            "  \"prop_balance_q16\": %u,\n"
            "  \"neg_space_ratio_q16\": %u,\n"
            "  \"edge_gini_q16\": %u,\n"
            "  \"focus_ratio_q16\": %u,\n"
            "  \"palette_entropy_q16\": %u,\n"
            "  \"tonal_span_q16\": %u,\n"
            "  \"sat_mean_q16\": %u,\n"
            "  \"y_mean_q16\": %u,\n"
            "  \"y_std_q16\": %u,\n"
            "  \"total_edge_energy\": %" PRIu64 ",\n"
            "  \"frame_digest64\": \"0x%016" PRIx64 "\"\n"
            "}\n",
            m.bilateral_sym_q16, m.ortho_align_q16, m.grad_coherence_q16,
            m.prop_balance_q16, m.neg_space_ratio_q16, m.edge_gini_q16,
            m.focus_ratio_q16, m.palette_entropy_q16, m.tonal_span_q16,
            m.sat_mean_q16, m.y_mean_q16, m.y_std_q16,
            m.total_edge_energy, m.frame_digest64);
    fclose(jf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: design_cli <selftest|extract <in.rgb24> <out_dir> <out.json>>\n");
        return 1;
    }
    if (strcmp(argv[1], "selftest") == 0) {
        return cmd_selftest();
    }
    if (strcmp(argv[1], "extract") == 0 && argc >= 5) {
        return cmd_extract(argv[2], argv[3], argv[4]);
    }
    fprintf(stderr, "Unknown args\n");
    return 1;
}
