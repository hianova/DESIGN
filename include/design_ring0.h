#ifndef DESIGN_RING0_H
#define DESIGN_RING0_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DESIGN_IMG_W        256U
#define DESIGN_IMG_H        256U
#define DESIGN_PIXELS       65536U
#define DESIGN_RGB24_BYTES  196608U
#define DESIGN_RGBA8_BYTES  262144U
#define DESIGN_TILES_1D     8U
#define DESIGN_TILES_TOTAL  64U
#define DESIGN_TILE_SIDE    32U
#define DESIGN_HALF_PIXELS  32768U
#define DESIGN_FG_PIXELS    16384U
#define DESIGN_HUE_BINS     12U
#define DESIGN_Q16_ONE      65536U

typedef struct {
    uint32_t bilateral_sym_q16;
    uint32_t ortho_align_q16;
    uint32_t grad_coherence_q16;
    uint32_t prop_balance_q16;
    uint32_t neg_space_ratio_q16;
    uint32_t edge_gini_q16;
    uint32_t focus_ratio_q16;
    uint32_t palette_entropy_q16;
    uint32_t tonal_span_q16;
    uint32_t sat_mean_q16;
    uint32_t y_mean_q16;
    uint32_t y_std_q16;
    uint64_t total_edge_energy;
    uint64_t frame_digest64;
} design_metrics_q16_t;

typedef struct {
    uint8_t hilbert_y32[32U * 32U];
    uint8_t hilbert_y64[64U * 64U];
    uint8_t hilbert_y128[128U * 128U];
    uint8_t hilbert_y256[256U * 256U];
    uint8_t left_half[128U * 256U];
    uint8_t mirror_right_half[128U * 256U];
    uint8_t upper_half[256U * 128U];
    uint8_t lower_half[256U * 128U];
    uint8_t center_fg[128U * 128U];
    uint8_t surround_bg[128U * 128U];
} design_info_streams_t;

uint32_t design_hilbert_d2xy(uint32_t n, uint32_t d, uint32_t *rx, uint32_t *ry);
uint32_t design_mirror_hilbert_d2xy(uint32_t n, uint32_t d, uint32_t *rx, uint32_t *ry);
uint64_t design_fnv1a64(const void *data, uint32_t len);
uint32_t design_isqrt_u64(uint64_t v);

void design_extract_streams(const uint8_t rgb24[DESIGN_RGB24_BYTES], design_info_streams_t *out);
void design_analyze_frame_q16(const uint8_t rgb24[DESIGN_RGB24_BYTES], design_metrics_q16_t *out);
int32_t design_fusion_score_q16(uint32_t w_info_q16, uint32_t w_bloom_q16,
                                int32_t info_feat_q16, int32_t bloom_feat_q16);

#ifdef __cplusplus
}
#endif

#endif
