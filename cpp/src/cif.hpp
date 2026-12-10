#pragma once
// FunASR CIF (cif_v1) numpy port for batch=1.
#include <cmath>
#include <cstddef>
#include <vector>

namespace pf {

// alpha: [T] (zero for padded frames), hidden: [T*D]; valid_n = real frames.
// Returns token count and sem [token_num*D].
inline int cif_frames(const std::vector<float>& alpha, const std::vector<float>& hidden,
                      int T, int D, int valid_n, int max_tokens,
                      std::vector<float>& sem) {
    const float kTail = 0.45f;
    std::vector<float> a(alpha.begin(), alpha.begin() + T);
    if (valid_n <= 0) {
        sem.clear();
        return 0;
    }
    a[valid_n - 1] += kTail;
    double sum = 0.0;
    for (int t = 0; t < T; ++t) sum += a[t];
    int token_num = static_cast<int>(std::floor(sum));
    if (token_num < 0) token_num = 0;
    if (token_num > max_tokens) token_num = max_tokens;
    sem.assign(static_cast<size_t>(token_num) * D, 0.f);
    if (token_num == 0) return 0;

    // prefix sum in double -> float (matches numpy float64 cumsum -> float32)
    std::vector<double> prefix(T, 0.0);
    double acc = 0.0;
    for (int t = 0; t < T; ++t) {
        acc += a[t];
        prefix[t] = acc;
    }
    // FunASR accumulates this prefix in float32; keep the same precision.
    std::vector<float> prefix_hidden(static_cast<size_t>(T) * D, 0.f);
    std::vector<float> pacc(D, 0.f);
    for (int t = 0; t < T; ++t) {
        const float* h = hidden.data() + static_cast<size_t>(t) * D;
        float* pa = pacc.data();
        float* ph = prefix_hidden.data() + static_cast<size_t>(t) * D;
        for (int d = 0; d < D; ++d) {
            pa[d] += a[t] * h[d];
            ph[d] = pa[d];
        }
    }

    std::vector<int> fire;
    std::vector<float> fires;
    fire.reserve(static_cast<size_t>(token_num) + 1);
    fires.reserve(static_cast<size_t>(token_num) + 1);
    for (int t = 0; t < T; ++t) {
        const float pf = static_cast<float>(prefix[t]);
        const float pf_floor = std::floor(pf);
        float dprev = 0.f;
        if (t > 0) dprev = std::floor(static_cast<float>(prefix[t - 1]));
        if (pf_floor - dprev > 0.f) {
            fire.push_back(t);
            fires.push_back(1.f + pf - pf_floor);
        }
    }
    const int nfire = static_cast<int>(fire.size());
    const int rows = nfire < token_num ? nfire : token_num;
    for (int k = 0; k < rows; ++k) {
        const int p = fire[k];
        const int pp = (k > 0) ? fire[k - 1] : -1;
        const float* cur = prefix_hidden.data() + static_cast<size_t>(p) * D;
        const float* prev = (pp >= 0) ? prefix_hidden.data() + static_cast<size_t>(pp) * D
                                      : nullptr;
        const float* hp = hidden.data() + static_cast<size_t>(p) * D;
        const float* hpp = (pp >= 0) ? hidden.data() + static_cast<size_t>(pp) * D : nullptr;
        const float rem = fires[k] - std::floor(fires[k]);
        const float rem_prev = (k > 0) ? (fires[k - 1] - std::floor(fires[k - 1])) : 0.f;
        float* out = sem.data() + static_cast<size_t>(k) * D;
        for (int d = 0; d < D; ++d) {
            float v = cur[d];
            if (prev) v -= prev[d];
            v += rem_prev * (hpp ? hpp[d] : 0.f);
            v -= rem * hp[d];
            out[d] = v;
        }
    }
    return token_num;
}

}  // namespace pf
