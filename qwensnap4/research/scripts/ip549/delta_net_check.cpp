// IP-549 step 13: the delta-net kernel of a build, on fixed random inputs with the model's shapes (32 heads, 128 x 128
// state, 16 q/k heads, 1,024 tokens). Writes the outputs and the end state to a file and prints the time of one call
// on 8 threads. Run it twice, with IP549_REC_OLD=2 (old NEON path) and without, and compare the files:
//   g++ -O2 -fopenmp -o delta_net_check delta_net_check.cpp -L<bin> -lggml -Wl,-rpath,<bin>
//   IP549_REC_OLD=2 ./delta_net_check old.bin ; ./delta_net_check new.bin ; ./delta_net_check --diff old.bin new.bin
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <omp.h>

extern "C" bool iqk_fused_delta_net(int head_dim, int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth);

int main(int argc, char ** argv) {
    if (argc == 4 && !strcmp(argv[1], "--diff")) {
        FILE * a = fopen(argv[2], "rb"), * b = fopen(argv[3], "rb");
        if (!a || !b) return 2;
        double max_abs = 0, max_err = 0, sum2 = 0, err2 = 0; size_t n = 0; float x, y;
        while (fread(&x, 4, 1, a) == 1 && fread(&y, 4, 1, b) == 1) {
            max_abs = std::fmax(max_abs, std::fabs(x)); max_err = std::fmax(max_err, std::fabs((double) x - y));
            sum2 += (double) x * x; err2 += ((double) x - y) * ((double) x - y); n++;
        }
        printf("{\"values\": %zu, \"largest_value\": %.4g, \"largest_difference\": %.4g, \"rms_difference_over_rms_value\": %.3g}\n", n, max_abs, max_err, std::sqrt(err2 / sum2));
        return 0;
    }
    const int hd = 128, nh = 32, gqa = 2, nt = argc > 2 ? atoi(argv[2]) : 1024, calls = 6;
    const float g_mean = argc > 3 ? atof(argv[3]) : -0.05f;   // log of the decay
    std::mt19937 rng(549);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) hd * nt * nh / gqa), k(q.size()), v((size_t) hd * nt * nh), g((size_t) nt * nh), beta(g.size());
    // q and k: unit vectors for each (head, token), as after the model's L2 norm
    for (auto * p : { &q, &k }) {
        for (size_t i = 0; i < p->size(); i += hd) {
            double s = 0;
            for (int j = 0; j < hd; ++j) { (*p)[i + j] = nd(rng); s += (double) (*p)[i + j] * (*p)[i + j]; }
            for (int j = 0; j < hd; ++j) (*p)[i + j] /= (float) std::sqrt(s);
        }
    }
    for (auto & x : v) x = nd(rng);
    for (auto & x : g) x = g_mean + 0.05f * nd(rng) - (rng() % 50 == 0 ? 3.0f : 0.0f);   // some strong decays
    for (auto & x : beta) x = nd(rng);
    std::vector<float> state((size_t) hd * hd * nh, 0.0f), out((size_t) hd * nh * nt + state.size());
    for (auto & x : state) x = 0.1f * nd(rng);
    double best = 1e9;
    for (int c = 0; c < calls; ++c) {
        const auto t0 = std::chrono::steady_clock::now();
        // v layout: [head_dim][token][head]: vnb1 = head_dim, vnb2 = head_dim * n_tokens (as the model's permuted tensor)
        #pragma omp parallel num_threads(8)
        iqk_fused_delta_net(hd, nh, gqa, 0, nt, 1, hd, (size_t) hd * nt, (size_t) hd * nt * nh, q.data(), k.data(), v.data(), g.data(), beta.data(),
                            state.data(), out.data(), state.data(), nullptr, hd * hd * nh, omp_get_thread_num(), 8);
        best = std::fmin(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    FILE * f = fopen(argv[1], "wb");
    fwrite(out.data(), 4, (size_t) hd * nh * nt, f); fwrite(state.data(), 4, state.size(), f); fclose(f);
    printf("{\"tokens\": %d, \"calls\": %d, \"best_ms\": %.2f}\n", nt, calls, best);
    return 0;
}
