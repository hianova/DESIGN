#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct DesignObsCell64 {
    float lum;
    float edge_mag;
    float abs_gx;
    float abs_gy;
    float sat;
    uint32_t palette_bin;
    uint32_t pad0;
    uint32_t pad1;
};

struct DesignStatsOut {
    float tile_energy[64];
    float tile_lum[64];
    float tile_sym_err[64];
    float tile_sat[64];
    float quadrant_mass[4];
    uint32_t palette_hist[12];
    float sym_diff_sum;
    float lum_abs_sum;
    uint32_t neg_space_tiles;
    float jxx;
    float jyy;
    float jortho;
    float jdiag;
    float sat_sum;
    float lum_sum;
};

struct DesignBloomMetrics {
    double bilateral_sym;
    double ortho_align;
    double grad_coherence;
    double prop_balance;
    double neg_space_ratio;
    double edge_gini;
    double focus_ratio;
    double palette_entropy;
    double tonal_span;
    double mean_sat;
    double mean_lum;
    double gpu_ms;
    uint32_t max_tg;
    float tile_energy[64];
    float tile_sym_err[64];
    float tile_lum[64];
    float tile_sat[64];
    uint32_t palette_hist[12];
    float quadrant_mass[4];
};

static bool run_gpu_frame(id<MTLDevice> dev,
                          id<MTLCommandQueue> queue,
                          id<MTLComputePipelineState> psoPrep,
                          id<MTLComputePipelineState> psoRed,
                          id<MTLTexture> tex,
                          id<MTLBuffer> cellBuf,
                          id<MTLBuffer> outBuf,
                          const uint8_t *rgba8,
                          DesignBloomMetrics *out) {
    MTLRegion region = MTLRegionMake2D(0, 0, 256, 256);
    [tex replaceRegion:region mipmapLevel:0 withBytes:rgba8 bytesPerRow:256 * 4];

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:psoPrep];
        [enc setTexture:tex atIndex:0];
        [enc setBuffer:cellBuf offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        [enc setComputePipelineState:psoRed];
        [enc setBuffer:cellBuf offset:0 atIndex:0];
        [enc setBuffer:outBuf offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return false;
        }

        double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (gpu_ms < 0.0 || !std::isfinite(gpu_ms)) {
            gpu_ms = 0.0;
        }

        const auto *cells = reinterpret_cast<const DesignObsCell64 *>([cellBuf contents]);
        const auto *st = reinterpret_cast<const DesignStatsOut *>([outBuf contents]);

        std::vector<double> tiles(64);
        double total_tile_e = 0.0;
        for (int i = 0; i < 64; ++i) {
            double e = static_cast<double>(st->tile_energy[i]);
            tiles[i] = e;
            total_tile_e += e;
        }
        std::sort(tiles.begin(), tiles.end());

        double gini = 0.0;
        double focus_ratio = 1.0;
        if (total_tile_e > 1e-4) {
            double pair_diff = 0.0;
            for (int i = 0; i < 64; ++i) {
                for (int j = i + 1; j < 64; ++j) {
                    pair_diff += (tiles[j] - tiles[i]);
                }
            }
            gini = pair_diff / (64.0 * total_tile_e);

            double bot_e = 0.0;
            for (int i = 0; i < 32; ++i) {
                bot_e += tiles[i];
            }
            double top_e = 0.0;
            for (int i = 48; i < 64; ++i) {
                top_e += tiles[i];
            }
            focus_ratio = (top_e / 16.0) / ((bot_e / 32.0) + 0.01);
        }

        std::vector<double> lums(4096);
        for (int i = 0; i < 4096; ++i) {
            lums[i] = static_cast<double>(cells[i].lum);
        }
        std::sort(lums.begin(), lums.end());
        double tonal_span = lums[static_cast<size_t>(4095 * 0.95)] - lums[static_cast<size_t>(4095 * 0.05)];

        double pent = 0.0;
        for (int b = 0; b < 12; ++b) {
            double p = static_cast<double>(st->palette_hist[b]) / 4096.0;
            if (p > 1e-12) {
                pent -= p * std::log2(p);
            }
        }

        double qsum = 0.0;
        for (int q = 0; q < 4; ++q) {
            qsum += static_cast<double>(st->quadrant_mass[q]);
        }
        double prop_balance = 1.0;
        if (qsum > 1e-4) {
            double dev = 0.0;
            for (int q = 0; q < 4; ++q) {
                dev += std::fabs(static_cast<double>(st->quadrant_mass[q]) / qsum - 0.25);
            }
            prop_balance = std::max(0.0, 1.0 - dev / 1.5);
        }

        double bilateral_sym = 1.0;
        if (st->lum_abs_sum > 1e-6f) {
            bilateral_sym = std::max(0.0, 1.0 - static_cast<double>(st->sym_diff_sum) / static_cast<double>(st->lum_abs_sum));
        }

        double jsum = static_cast<double>(st->jxx) + static_cast<double>(st->jyy);
        double coh = (jsum > 1e-6) ? (std::fabs(static_cast<double>(st->jxx) - static_cast<double>(st->jyy)) / jsum) : 0.0;

        double osum = static_cast<double>(st->jortho) + static_cast<double>(st->jdiag);
        double ortho = (osum > 1e-3) ? (std::max(0.0, static_cast<double>(st->jortho) - static_cast<double>(st->jdiag)) / osum) : 0.0;

        out->bilateral_sym = bilateral_sym;
        out->ortho_align = ortho;
        out->grad_coherence = coh;
        out->prop_balance = prop_balance;
        out->neg_space_ratio = static_cast<double>(st->neg_space_tiles) / 64.0;
        out->edge_gini = gini;
        out->focus_ratio = focus_ratio;
        out->palette_entropy = pent;
        out->tonal_span = tonal_span;
        out->mean_sat = static_cast<double>(st->sat_sum) / 4096.0;
        out->mean_lum = static_cast<double>(st->lum_sum) / 4096.0;
        out->gpu_ms = gpu_ms;
        out->max_tg = static_cast<uint32_t>(std::min([psoPrep maxTotalThreadsPerThreadgroup],
                                                     [psoRed maxTotalThreadsPerThreadgroup]));
        for (int i = 0; i < 64; ++i) {
            out->tile_energy[i] = st->tile_energy[i];
            out->tile_sym_err[i] = st->tile_sym_err[i];
            out->tile_lum[i] = st->tile_lum[i];
            out->tile_sat[i] = st->tile_sat[i];
        }
        for (int b = 0; b < 12; ++b) {
            out->palette_hist[b] = st->palette_hist[b];
        }
        for (int q = 0; q < 4; ++q) {
            out->quadrant_mass[q] = st->quadrant_mass[q];
        }
        (void)dev;
    }
    return true;
}

static bool load_rgba8(const char *path, std::vector<uint8_t> &buf) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    buf.resize(256 * 256 * 4);
    size_t n = fread(buf.data(), 1, buf.size(), fp);
    fclose(fp);
    return n == buf.size();
}

static void print_float_array(FILE *fp, const char *key, const float *vals, size_t count, bool comma) {
    fprintf(fp, "      \"%s\": [", key);
    for (size_t i = 0; i < count; ++i) {
        fprintf(fp, "%s%.6f", (i > 0) ? ", " : "", static_cast<double>(vals[i]));
    }
    fprintf(fp, "]%s\n", comma ? "," : "");
}

static void print_uint_array(FILE *fp, const char *key, const uint32_t *vals, size_t count, bool comma) {
    fprintf(fp, "      \"%s\": [", key);
    for (size_t i = 0; i < count; ++i) {
        fprintf(fp, "%s%u", (i > 0) ? ", " : "", vals[i]);
    }
    fprintf(fp, "]%s\n", comma ? "," : "");
}

static void print_metrics_json(FILE *fp,
                               const char *name,
                               const DesignBloomMetrics &m,
                               bool emit_maps,
                               bool comma) {
    fprintf(fp,
            "    {\n"
            "      \"id\": \"%s\",\n"
            "      \"bilateral_sym\": %.6f,\n"
            "      \"ortho_align\": %.6f,\n"
            "      \"grad_coherence\": %.6f,\n"
            "      \"prop_balance\": %.6f,\n"
            "      \"neg_space_ratio\": %.6f,\n"
            "      \"edge_gini\": %.6f,\n"
            "      \"focus_ratio\": %.6f,\n"
            "      \"palette_entropy\": %.6f,\n"
            "      \"tonal_span\": %.6f,\n"
            "      \"mean_sat\": %.6f,\n"
            "      \"mean_lum\": %.6f,\n"
            "      \"gpu_ms\": %.6f,\n"
            "      \"max_tg\": %u%s\n",
            name, m.bilateral_sym, m.ortho_align, m.grad_coherence, m.prop_balance,
            m.neg_space_ratio, m.edge_gini, m.focus_ratio, m.palette_entropy,
            m.tonal_span, m.mean_sat, m.mean_lum, m.gpu_ms, m.max_tg,
            emit_maps ? "," : "");
    if (emit_maps) {
        print_float_array(fp, "tile_energy", m.tile_energy, 64, true);
        print_float_array(fp, "tile_sym_err", m.tile_sym_err, 64, true);
        print_float_array(fp, "tile_lum", m.tile_lum, 64, true);
        print_float_array(fp, "tile_sat", m.tile_sat, 64, true);
        print_uint_array(fp, "palette_hist", m.palette_hist, 12, true);
        print_float_array(fp, "quadrant_mass", m.quadrant_mass, 4, false);
    }
    fprintf(fp, "    }%s\n", comma ? "," : "");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: design_metal_vision --shader <path.metal> <--selftest | [--single] <in.rgba8> --out-json <out> | --batch <manifest> --out-json <out>> [--maps]\n");
        return 1;
    }

    const char *shader_path = "shaders/design_bloom.metal";
    bool selftest = false;
    bool emit_maps = false;
    const char *single_in = nullptr;
    const char *batch_in = nullptr;
    const char *out_json = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--selftest") == 0) {
            selftest = true;
        } else if (strcmp(argv[i], "--maps") == 0) {
            emit_maps = true;
        } else if (strcmp(argv[i], "--shader") == 0 && i + 1 < argc) {
            shader_path = argv[++i];
        } else if (strcmp(argv[i], "--single") == 0 && i + 1 < argc) {
            single_in = argv[++i];
        } else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
            batch_in = argv[++i];
        } else if ((strcmp(argv[i], "--json") == 0 || strcmp(argv[i], "--out-json") == 0) && i + 1 < argc) {
            out_json = argv[++i];
        } else if (argv[i][0] != '-') {
            single_in = argv[i];
        }
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
        fprintf(stderr, "No Metal GPU device found\n");
        return 1;
    }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    NSError *err = nil;
    NSString *srcPath = [NSString stringWithUTF8String:shader_path];
    NSString *srcText = [NSString stringWithContentsOfFile:srcPath encoding:NSUTF8StringEncoding error:&err];
    if (!srcText) {
        fprintf(stderr, "Failed reading Metal shader %s: %s\n", shader_path,
                err ? [[err localizedDescription] UTF8String] : "unknown");
        return 1;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [dev newLibraryWithSource:srcText options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "Failed compiling Metal shader %s: %s\n", shader_path,
                err ? [[err localizedDescription] UTF8String] : "unknown");
        return 1;
    }

    id<MTLFunction> fnPrep = [lib newFunctionWithName:@"k_design_vision_prep"];
    id<MTLFunction> fnRed = [lib newFunctionWithName:@"k_design_reduce_tiles"];
    if (!fnPrep || !fnRed) {
        fprintf(stderr, "Metal kernel functions not found in %s\n", shader_path);
        return 1;
    }
    id<MTLComputePipelineState> psoPrep = [dev newComputePipelineStateWithFunction:fnPrep error:&err];
    id<MTLComputePipelineState> psoRed = [dev newComputePipelineStateWithFunction:fnRed error:&err];
    if (!psoPrep || !psoRed) {
        fprintf(stderr, "Pipeline creation failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        return 1;
    }

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:256
                                                                                 height:256
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    id<MTLBuffer> cellBuf = [dev newBufferWithLength:4096 * sizeof(DesignObsCell64)
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> outBuf = [dev newBufferWithLength:sizeof(DesignStatsOut)
                                            options:MTLResourceStorageModeShared];

    if (selftest) {
        std::vector<uint8_t> noise(256 * 256 * 4, 255);
        std::vector<uint8_t> arch(256 * 256 * 4, 255);
        uint64_t rng = UINT64_C(0x9E3779B97F4A7C15);
        for (uint32_t i = 0; i < 256U * 256U; ++i) {
            rng ^= rng >> 12U;
            rng ^= rng << 25U;
            rng ^= rng >> 27U;
            uint64_t r64 = rng * UINT64_C(0x2545F4914F6CDD1D);
            noise[i * 4 + 0] = static_cast<uint8_t>((r64 >> 56U) & 0xFFU);
            noise[i * 4 + 1] = static_cast<uint8_t>((r64 >> 48U) & 0xFFU);
            noise[i * 4 + 2] = static_cast<uint8_t>((r64 >> 40U) & 0xFFU);

            uint32_t x = i & 255U;
            uint32_t y = i >> 8U;
            /* Strictly bilaterally symmetric around x=127.5 */
            uint32_t dx = (x < 128U) ? (127U - x) : (x - 128U);
            uint8_t r = 24U, g = 28U, b = 36U;
            if (dx < 72U && y >= 48U && y < 224U) {
                if (y < 68U || y >= 204U) {
                    /* Architrave & stylobate */
                    r = 215U; g = 205U; b = 190U;
                } else if ((dx >= 12U && dx < 20U) || (dx >= 36U && dx < 44U) || (dx >= 60U && dx < 68U)) {
                    /* Symmetric colonnade shafts */
                    r = 228U; g = 220U; b = 206U;
                } else if (dx < 10U && ((dx & 3U) == 0U || (y & 3U) == 0U)) {
                    /* Central architectural lattice */
                    r = 240U; g = 232U; b = 216U;
                } else {
                    r = 68U; g = 74U; b = 88U;
                }
            }
            arch[i * 4 + 0] = r;
            arch[i * 4 + 1] = g;
            arch[i * 4 + 2] = b;
        }

        DesignBloomMetrics m_noise{}, m_arch{};
        if (!run_gpu_frame(dev, queue, psoPrep, psoRed, tex, cellBuf, outBuf, noise.data(), &m_noise) ||
            !run_gpu_frame(dev, queue, psoPrep, psoRed, tex, cellBuf, outBuf, arch.data(), &m_arch)) {
            fprintf(stderr, "Metal selftest execution failed\n");
            return 1;
        }
        if (m_arch.max_tg < 512U ||
            m_arch.bilateral_sym <= m_noise.bilateral_sym ||
            m_arch.edge_gini <= m_noise.edge_gini) {
            fprintf(stderr,
                    "Metal selftest gate failed: tg=%u sym(arch=%.4f, noise=%.4f) gini(arch=%.4f, noise=%.4f)\n",
                    m_arch.max_tg, m_arch.bilateral_sym, m_noise.bilateral_sym,
                    m_arch.edge_gini, m_noise.edge_gini);
            return 1;
        }
        printf("DESIGN_BLOOM_METAL_SELFTEST_PASS (device=%s, max_tg=%u, arch_sym=%.4f vs noise=%.4f, arch_gini=%.4f vs noise=%.4f, arch_ortho=%.4f, arch_neg=%.3f, gpu_ms=%.3f)\n",
               [[dev name] UTF8String], m_arch.max_tg,
               m_arch.bilateral_sym, m_noise.bilateral_sym,
               m_arch.edge_gini, m_noise.edge_gini,
               m_arch.ortho_align, m_arch.neg_space_ratio, m_arch.gpu_ms);
        return 0;
    }

    if (batch_in) {
        FILE *mf = fopen(batch_in, "r");
        if (!mf) {
            fprintf(stderr, "Cannot open batch manifest %s\n", batch_in);
            return 1;
        }
        std::vector<std::pair<std::string, std::string>> items;
        char id_buf[256], path_buf[1024];
        while (fscanf(mf, "%255s %1023s", id_buf, path_buf) == 2) {
            items.emplace_back(id_buf, path_buf);
        }
        fclose(mf);

        FILE *outf = out_json ? fopen(out_json, "w") : stdout;
        if (!outf) {
            fprintf(stderr, "Cannot open output JSON %s\n", out_json);
            return 1;
        }
        fprintf(outf, "{\n  \"device\": \"%s\",\n  \"results\": [\n", [[dev name] UTF8String]);
        std::vector<uint8_t> pix;
        double total_gpu_ms = 0.0;
        for (size_t idx = 0; idx < items.size(); ++idx) {
            if (!load_rgba8(items[idx].second.c_str(), pix)) {
                fprintf(stderr, "Failed loading %s\n", items[idx].second.c_str());
                if (out_json) fclose(outf);
                return 1;
            }
            DesignBloomMetrics m{};
            if (!run_gpu_frame(dev, queue, psoPrep, psoRed, tex, cellBuf, outBuf, pix.data(), &m)) {
                fprintf(stderr, "GPU execution failed on %s\n", items[idx].second.c_str());
                if (out_json) fclose(outf);
                return 1;
            }
            total_gpu_ms += m.gpu_ms;
            print_metrics_json(outf, items[idx].first.c_str(), m, emit_maps, idx + 1 < items.size());
        }
        fprintf(outf, "  ],\n  \"total_gpu_ms\": %.6f\n}\n", total_gpu_ms);
        if (out_json) fclose(outf);
        return 0;
    }

    if (single_in) {
        std::vector<uint8_t> pix;
        if (!load_rgba8(single_in, pix)) {
            fprintf(stderr, "Failed loading %s\n", single_in);
            return 1;
        }
        DesignBloomMetrics m{};
        if (!run_gpu_frame(dev, queue, psoPrep, psoRed, tex, cellBuf, outBuf, pix.data(), &m)) {
            fprintf(stderr, "GPU execution failed on %s\n", single_in);
            return 1;
        }
        FILE *outf = out_json ? fopen(out_json, "w") : stdout;
        if (!outf) {
            fprintf(stderr, "Cannot open output JSON %s\n", out_json);
            return 1;
        }
        fprintf(outf, "{\n  \"device\": \"%s\",\n  \"results\": [\n", [[dev name] UTF8String]);
        print_metrics_json(outf, single_in, m, emit_maps, false);
        fprintf(outf, "  ]\n}\n");
        if (out_json) fclose(outf);
        return 0;
    }

    return 1;
}
