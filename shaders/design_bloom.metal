#include <metal_stdlib>
using namespace metal;

struct DesignObsCell64 {
    float lum;
    float edge_mag;
    float abs_gx;
    float abs_gy;
    float sat;
    uint  palette_bin;
    uint  pad0;
    uint  pad1;
};

struct DesignStatsOut {
    float tile_energy[64];
    float tile_lum[64];
    float tile_sym_err[64];
    float tile_sat[64];
    float quadrant_mass[4];
    uint  palette_hist[12];
    float sym_diff_sum;
    float lum_abs_sum;
    uint  neg_space_tiles;
    float jxx;
    float jyy;
    float jortho;
    float jdiag;
    float sat_sum;
    float lum_sum;
};

inline float design_block_lum(texture2d<half, access::read> img, int bx, int by) {
    int cx = clamp(bx, 0, 63);
    int cy = clamp(by, 0, 63);
    float a = 0.0f;
    for (int yy = 0; yy < 2; ++yy) {
        for (int xx = 0; xx < 2; ++xx) {
            half4 c = img.read(uint2(uint(cx * 4 + xx * 2 + 1), uint(cy * 4 + yy * 2 + 1)));
            a += 0.299f * float(c.r) + 0.587f * float(c.g) + 0.114f * float(c.b);
        }
    }
    return a * 0.25f;
}

inline uint design_palette_bin(float r, float g, float b, float lum) {
    float mx = max(r, max(g, b));
    float mn = min(r, min(g, b));
    float chroma = mx - mn;
    if (chroma < 0.06f) {
        if (lum < 0.33f) return 0u;
        if (lum < 0.67f) return 1u;
        return 2u;
    }
    float h = 0.0f;
    if (mx == r) {
        h = (g - b) / chroma;
        if (h < 0.0f) h += 6.0f;
    } else if (mx == g) {
        h = 2.0f + (b - r) / chroma;
    } else {
        h = 4.0f + (r - g) / chroma;
    }
    float h_norm = h * (1.0f / 6.0f);
    uint hue_bin = min(uint(h_norm * 9.0f), 8u);
    return 3u + hue_bin;
}

kernel void k_design_vision_prep(texture2d<half, access::read> img [[texture(0)]],
                                 device DesignObsCell64 *cells [[buffer(0)]],
                                 uint2 tid [[thread_position_in_threadgroup]],
                                 uint2 gid [[thread_position_in_grid]]) {
    threadgroup float tg_lum[10][10];
    float lum = 0.0f;
    float sat = 0.0f;
    uint pbin = 0u;

    if (gid.x < 64u && gid.y < 64u) {
        float lum_acc = 0.0f;
        float sat_acc = 0.0f;
        float r_acc = 0.0f;
        float g_acc = 0.0f;
        float b_acc = 0.0f;
        for (uint dy = 0u; dy < 4u; ++dy) {
            for (uint dx = 0u; dx < 4u; ++dx) {
                uint2 p = uint2(gid.x * 4u + dx, gid.y * 4u + dy);
                half4 c = img.read(p);
                float r = float(c.r), g = float(c.g), b = float(c.b);
                r_acc += r;
                g_acc += g;
                b_acc += b;
                float y = 0.299f * r + 0.587f * g + 0.114f * b;
                lum_acc += y;
                float mx = max(r, max(g, b));
                float mn = min(r, min(g, b));
                sat_acc += (mx > 1e-4f) ? ((mx - mn) / mx) : 0.0f;
            }
        }
        lum = lum_acc * (1.0f / 16.0f);
        sat = sat_acc * (1.0f / 16.0f);
        pbin = design_palette_bin(r_acc * (1.0f / 16.0f),
                                  g_acc * (1.0f / 16.0f),
                                  b_acc * (1.0f / 16.0f),
                                  lum);
    }

    int ix = int(gid.x);
    int iy = int(gid.y);
    tg_lum[tid.y + 1u][tid.x + 1u] = lum;
    if (tid.x == 0u) tg_lum[tid.y + 1u][0u] = design_block_lum(img, ix - 1, iy);
    if (tid.x == 7u) tg_lum[tid.y + 1u][9u] = design_block_lum(img, ix + 1, iy);
    if (tid.y == 0u) tg_lum[0u][tid.x + 1u] = design_block_lum(img, ix, iy - 1);
    if (tid.y == 7u) tg_lum[9u][tid.x + 1u] = design_block_lum(img, ix, iy + 1);
    if (tid.x == 0u && tid.y == 0u) tg_lum[0u][0u] = design_block_lum(img, ix - 1, iy - 1);
    if (tid.x == 7u && tid.y == 0u) tg_lum[0u][9u] = design_block_lum(img, ix + 1, iy - 1);
    if (tid.x == 0u && tid.y == 7u) tg_lum[9u][0u] = design_block_lum(img, ix - 1, iy + 1);
    if (tid.x == 7u && tid.y == 7u) tg_lum[9u][9u] = design_block_lum(img, ix + 1, iy + 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }

    float p00 = tg_lum[tid.y][tid.x];
    float p01 = tg_lum[tid.y][tid.x + 1u];
    float p02 = tg_lum[tid.y][tid.x + 2u];
    float p10 = tg_lum[tid.y + 1u][tid.x];
    float p12 = tg_lum[tid.y + 1u][tid.x + 2u];
    float p20 = tg_lum[tid.y + 2u][tid.x];
    float p21 = tg_lum[tid.y + 2u][tid.x + 1u];
    float p22 = tg_lum[tid.y + 2u][tid.x + 2u];

    float gx = abs((p02 + 2.0f * p12 + p22) - (p00 + 2.0f * p10 + p20));
    float gy = abs((p20 + 2.0f * p21 + p22) - (p00 + 2.0f * p01 + p02));

    uint idx = gid.y * 64u + gid.x;
    cells[idx] = DesignObsCell64{lum, gx + gy, gx, gy, sat, pbin, 0u, 0u};
}

kernel void k_design_reduce_tiles(device const DesignObsCell64 *cells [[buffer(0)]],
                                  device DesignStatsOut *out [[buffer(1)]],
                                  uint gid [[thread_position_in_grid]]) {
    threadgroup float tg_tile_e[64];
    if (gid < 64u) {
        uint tx = gid & 7u;
        uint ty = gid >> 3u;
        float e_sum = 0.0f;
        float l_sum = 0.0f;
        float sym_err_sum = 0.0f;
        float sat_tile_sum = 0.0f;
        for (uint ly = 0u; ly < 8u; ++ly) {
            uint y = ty * 8u + ly;
            for (uint lx = 0u; lx < 8u; ++lx) {
                uint x = tx * 8u + lx;
                DesignObsCell64 c = cells[y * 64u + x];
                DesignObsCell64 cm = cells[y * 64u + (63u - x)];
                e_sum += c.edge_mag;
                l_sum += c.lum;
                sym_err_sum += abs(c.lum - cm.lum) + abs(c.edge_mag - cm.edge_mag);
                sat_tile_sum += c.sat;
            }
        }
        float e_avg = e_sum * (1.0f / 64.0f);
        tg_tile_e[gid] = e_avg;
        out->tile_energy[gid] = e_avg;
        out->tile_lum[gid] = l_sum * (1.0f / 64.0f);
        out->tile_sym_err[gid] = sym_err_sum * (1.0f / 64.0f);
        out->tile_sat[gid] = sat_tile_sum * (1.0f / 64.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid == 0u) {
        for (uint b = 0u; b < 12u; ++b) {
            out->palette_hist[b] = 0u;
        }
        for (uint q = 0u; q < 4u; ++q) {
            out->quadrant_mass[q] = 0.0f;
        }
        uint neg_tiles = 0u;
        for (uint t = 0u; t < 64u; ++t) {
            if (tg_tile_e[t] < 0.12f) {
                neg_tiles++;
            }
        }
        out->neg_space_tiles = neg_tiles;

        float qm0 = 0.0f, qm1 = 0.0f, qm2 = 0.0f, qm3 = 0.0f;
        float sym_diff = 0.0f, lum_abs = 0.0f;
        float jxx = 0.0f, jyy = 0.0f, jortho = 0.0f, jdiag = 0.0f;
        float sat_s = 0.0f, lum_s = 0.0f;

        for (uint y = 0u; y < 64u; ++y) {
            for (uint x = 0u; x < 64u; ++x) {
                DesignObsCell64 c = cells[y * 64u + x];
                out->palette_hist[min(c.palette_bin, 11u)]++;

                float w = c.edge_mag;
                uint qx = (x >= 32u) ? 1u : 0u;
                uint qy = (y >= 32u) ? 2u : 0u;
                uint qidx = qx | qy;
                if (qidx == 0u) qm0 += w;
                else if (qidx == 1u) qm1 += w;
                else if (qidx == 2u) qm2 += w;
                else qm3 += w;

                jxx += c.abs_gx * c.abs_gx;
                jyy += c.abs_gy * c.abs_gy;
                if (c.abs_gx >= 2.0f * c.abs_gy || c.abs_gy >= 2.0f * c.abs_gx) {
                    jortho += w;
                } else {
                    jdiag += w;
                }
                sat_s += c.sat;
                lum_s += c.lum;
            }

            for (uint x = 0u; x < 32u; ++x) {
                DesignObsCell64 cL = cells[y * 64u + x];
                DesignObsCell64 cR = cells[y * 64u + (63u - x)];
                sym_diff += abs(cL.lum - cR.lum) + 0.5f * abs(cL.edge_mag - cR.edge_mag);
                lum_abs += (cL.lum + cR.lum) + 0.5f * (cL.edge_mag + cR.edge_mag);
            }
        }

        out->quadrant_mass[0] = qm0;
        out->quadrant_mass[1] = qm1;
        out->quadrant_mass[2] = qm2;
        out->quadrant_mass[3] = qm3;
        out->sym_diff_sum = sym_diff;
        out->lum_abs_sum = lum_abs;
        out->jxx = jxx;
        out->jyy = jyy;
        out->jortho = jortho;
        out->jdiag = jdiag;
        out->sat_sum = sat_s;
        out->lum_sum = lum_s;
    }
}
