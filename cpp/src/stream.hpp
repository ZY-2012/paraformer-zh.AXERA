#pragma once
// True chunk-state streaming inference for paraformer-zh-streaming (C++).
//
// Encoder : 5 subgraphs x 10 layers, k/v caches (look_back=2 -> 20 frames).
// Predictor: CPU FP32 (conv1d + linear + sigmoid) -- NPU CIF alpha quantization drifts.
// Decoder : K=1, 16 FSMN caches carried across tokens/chunks.
// CIF     : online integrate/frame state carried on host.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ax_runner.hpp"
#include "frontend.hpp"
#include "tokens.hpp"
#include "wav.hpp"

namespace pf {

namespace stream_detail {

constexpr int T = 15;        // window: 5 look-back + 10 new
constexpr int CHUNK = 10;    // new frames per step (600 ms)
constexpr int LOOKAHEAD = 5; // context frames
constexpr int DIM = 560;
constexpr int HID = 512;
constexpr int NC = 16;            // decoder FSMN caches
constexpr int NKV = 20;           // encoder k/v caches per subgraph
constexpr int KV_SIZE = 4 * 20 * 128;
constexpr int DC_SIZE = HID * 10;
constexpr int VOCAB = 8404;
constexpr float SCALE = 22.627416997969522f;  // sqrt(512)

inline bool file_ok(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// n x DIM positional encoding starting at frame `start` (matches numpy float32 path).
inline void pe_online(int n, int start, std::vector<float>& pe) {
    pe.assign(static_cast<size_t>(n) * DIM, 0.f);
    if (n <= 0) return;
    const double log_inc = std::log(10000.0) / (DIM / 2 - 1);
    float inv[DIM / 2];
    for (int j = 0; j < DIM / 2; ++j)
        inv[j] = static_cast<float>(std::exp(-log_inc * j));
    for (int t = 0; t < n; ++t) {
        const float pos = static_cast<float>(1 + start + t);
        float* row = pe.data() + static_cast<size_t>(t) * DIM;
        for (int j = 0; j < DIM / 2; ++j) {
            const float s = pos * inv[j];
            row[j] = std::sin(s);
            row[DIM / 2 + j] = std::cos(s);
        }
    }
}

inline int argmax(const float* p, int n) {
    int best = 0;
    float bv = p[0];
    for (int i = 1; i < n; ++i)
        if (p[i] > bv) { bv = p[i]; best = i; }
    return best;
}

struct PredWeights {
    std::vector<float> conv;  // transposed to [k][o][i]
    std::vector<float> cb, lw, lb;
    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            std::fprintf(stderr, "cannot open predictor weights %s\n", path.c_str());
            return false;
        }
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        const size_t expect = (static_cast<size_t>(HID) * HID * 3 + HID + HID + 1) * 4;
        if (sz < 0 || static_cast<size_t>(sz) != expect) {
            std::fprintf(stderr, "predictor.bin size %ld != %zu\n", sz, expect);
            std::fclose(f);
            return false;
        }
        std::vector<float> raw(static_cast<size_t>(sz) / 4);
        const size_t got = std::fread(raw.data(), 1, static_cast<size_t>(sz), f);
        std::fclose(f);
        if (got != static_cast<size_t>(sz)) return false;
        // raw layout: conv_w [o][i][k] (PyTorch conv1d), conv_b [o], lin_w [o], lin_b [1]
        conv.assign(static_cast<size_t>(HID) * HID * 3, 0.f);
        const float* cw = raw.data();
        for (int o = 0; o < HID; ++o)
            for (int i = 0; i < HID; ++i)
                for (int k = 0; k < 3; ++k)
                    conv[static_cast<size_t>(k) * HID * HID + static_cast<size_t>(o) * HID + i] =
                        cw[(static_cast<size_t>(o) * HID + i) * 3 + k];
        size_t off = static_cast<size_t>(HID) * HID * 3;
        cb.assign(raw.begin() + off, raw.begin() + off + HID);
        off += HID;
        lw.assign(raw.begin() + off, raw.begin() + off + HID);
        off += HID;
        lb.assign(raw.begin() + off, raw.begin() + off + 1);
        return true;
    }

    // enc [V,512] -> alpha [T] (rest zero)
    void compute(const float* enc, int v, std::vector<float>& alpha) const {
        alpha.assign(T, 0.f);
        std::vector<float> y(HID, 0.f);
        std::vector<float> acc(static_cast<size_t>(v) * HID, 0.f);
        for (int k = 0; k < 3; ++k) {
            const float* w = conv.data() + static_cast<size_t>(k) * HID * HID;
            for (int t = 0; t < v; ++t) {
                const int row = t + k - 1;
                if (row < 0 || row >= v) continue;
                const float* x = enc + static_cast<size_t>(row) * HID;
                float* a = acc.data() + static_cast<size_t>(t) * HID;
                for (int o = 0; o < HID; ++o) {
                    const float* wo = w + static_cast<size_t>(o) * HID;
                    float s = 0.f;
                    for (int i = 0; i < HID; ++i) s += x[i] * wo[i];
                    a[o] += s;
                }
            }
        }
        for (int t = 0; t < v; ++t) {
            const float* a = acc.data() + static_cast<size_t>(t) * HID;
            float s = lb[0];
            for (int o = 0; o < HID; ++o) {
                const float yv = a[o] + cb[o];
                if (yv > 0.f) s += yv * lw[o];
            }
            alpha[t] = 1.f / (1.f + std::exp(-s));
        }
    }
};

}  // namespace stream_detail

// Returns true on success. Prints incremental text per 600 ms chunk.
inline bool run_state_stream(const std::string& models_dir, const Wav& wav, Frontend& fe,
                             const std::vector<std::string>& tokens, bool verbose) {
    using namespace stream_detail;
    const double t0 = now_ms();

    AxModel encs[5];
    for (int g = 0; g < 5; ++g) {
        const std::string p = models_dir + "/encoder_g" + std::to_string(g) + ".axmodel";
        if (!encs[g].load(p)) return false;
    }
    AxModel dec;
    if (!dec.load(models_dir + "/decoder_T15_K1.axmodel")) return false;

    std::string pred_path;
    for (const std::string& cand : {models_dir + "/assets/predictor.bin",
                                    models_dir + "/../assets/predictor.bin"}) {
        if (file_ok(cand)) { pred_path = cand; break; }
    }
    if (pred_path.empty()) {
        std::fprintf(stderr, "predictor.bin not found (assets/predictor.bin)\n");
        return false;
    }
    PredWeights pw;
    if (!pw.load(pred_path)) return false;
    const double t_load = now_ms() - t0;

    std::vector<float> lfr;
    int n = 0;
    if (!fe.compute(wav.samples, lfr, n)) return false;
    if (n <= 0) return true;

    // encoder k/v caches
    std::vector<std::vector<float>> ec(5 * NKV, std::vector<float>(KV_SIZE, 0.f));
    // decoder FSMN caches
    std::vector<std::vector<float>> dc(NC, std::vector<float>(DC_SIZE, 0.f));

    std::vector<float> prev(static_cast<size_t>(LOOKAHEAD) * DIM, 0.f);
    std::vector<float> ch(HID, 0.f);
    float ca = 0.f;
    std::vector<int> ids;
    std::vector<float> speech(static_cast<size_t>(T) * DIM, 0.f);
    std::vector<float> xnew, pe, window, alpha, encbuf, hidden;
    std::vector<float> hrows;
    std::vector<float> al;
    std::vector<float> frames(HID, 0.f);
    std::vector<std::vector<float>> sems;

    int idx = 0;
    int start = 0;
    int updates = 0;
    double t_first = -1.0;
    double t_enc = 0, t_pred = 0, t_cif = 0, t_dec = 0;
    const double ts = now_ms();

    while (true) {
        int take;
        bool final;
        const int rem = n - idx;
        if (rem >= CHUNK) { take = CHUNK; idx += CHUNK; final = false; }
        else if (rem > 0) { take = rem; idx = n; final = true; }
        else { take = 0; final = true; }

        // x_new = new * SCALE + PE(new, start)
        pe_online(take, start, pe);
        xnew.resize(static_cast<size_t>(take) * DIM);
        for (int t = 0; t < take; ++t) {
            const float* src = lfr.data() + static_cast<size_t>(start + t) * DIM;
            float* dst = xnew.data() + static_cast<size_t>(t) * DIM;
            const float* pp = pe.data() + static_cast<size_t>(t) * DIM;
            for (int d = 0; d < DIM; ++d) dst[d] = src[d] * SCALE + pp[d];
        }
        start += take;

        const int valid = LOOKAHEAD + take;
        window.resize(static_cast<size_t>(valid) * DIM);
        std::memcpy(window.data(), prev.data(), static_cast<size_t>(LOOKAHEAD) * DIM * 4);
        if (take > 0)
            std::memcpy(window.data() + static_cast<size_t>(LOOKAHEAD) * DIM, xnew.data(),
                        static_cast<size_t>(take) * DIM * 4);
        // prev = last LOOKAHEAD rows of the window
        const int keep = std::min(LOOKAHEAD, valid);
        std::memcpy(prev.data(), window.data() + static_cast<size_t>(valid - keep) * DIM,
                    static_cast<size_t>(keep) * DIM * 4);

        // encoder chain
        std::fill(speech.begin(), speech.end(), 0.f);
        std::memcpy(speech.data(), window.data(), static_cast<size_t>(valid) * DIM * 4);
        const double ta = now_ms();
        std::vector<float> x = speech;  // g0 input 15x560
        for (int g = 0; g < 5; ++g) {
            if (!encs[g].set("hidden", x.data(), x.size())) return false;
            for (int i = 0; i < NKV; ++i) {
                if (!encs[g].set("in_cache_" + std::to_string(i), ec[g * NKV + i].data(), KV_SIZE))
                    return false;
            }
            if (!encs[g].run()) return false;
            hidden = encs[g].get("hidden_out", static_cast<size_t>(T) * HID);
            if (hidden.empty()) return false;
            for (int i = 0; i < NKV; ++i) {
                if (!encs[g].get("out_cache_" + std::to_string(i), ec[g * NKV + i].data(), KV_SIZE))
                    return false;
            }
            x.swap(hidden);
        }
        const double tb = now_ms();
        encbuf = x;  // 15x512

        // CPU predictor (alpha on valid frames)
        pw.compute(encbuf.data(), valid, alpha);
        const double tc = now_ms();

        // online CIF
        const int H = 1 + T + (final ? 1 : 0);
        hrows.assign(static_cast<size_t>(H) * HID, 0.f);
        al.assign(H, 0.f);
        std::memcpy(hrows.data(), ch.data(), HID * 4);
        std::memcpy(hrows.data() + HID, encbuf.data(), static_cast<size_t>(T) * HID * 4);
        al[0] = ca;
        for (int t = 0; t < T; ++t) {
            float a = (t < valid) ? alpha[t] : 0.f;
            if (!final && t >= CHUNK) a = 0.f;
            al[1 + t] = a;
        }
        if (final) al[H - 1] = 0.45f;

        double integ = 0.0;
        std::fill(frames.begin(), frames.end(), 0.f);
        sems.clear();
        for (int t = 0; t < H; ++t) {
            const float at = al[t];
            const float* h = hrows.data() + static_cast<size_t>(t) * HID;
            if (static_cast<double>(at) + integ < 1.0) {
                integ += at;
                for (int d = 0; d < HID; ++d) frames[d] += at * h[d];
            } else {
                const float w = static_cast<float>(1.0 - integ);
                for (int d = 0; d < HID; ++d) frames[d] += w * h[d];
                sems.push_back(frames);
                integ += at;
                integ -= 1.0;
                std::fill(frames.begin(), frames.end(), 0.f);
                for (int d = 0; d < HID; ++d) frames[d] = static_cast<float>(integ) * h[d];
            }
        }
        ca = static_cast<float>(integ);
        for (int d = 0; d < HID; ++d)
            ch[d] = (integ > 0.0) ? static_cast<float>(frames[d] / integ) : frames[d];
        const double td = now_ms();

        // decoder: one token per CIF frame
        std::vector<float> m4(T, 0.f);
        for (int i = 0; i < T; ++i) m4[i] = (i < valid) ? 0.f : -10000.f;
        const float tmask = 1.f;
        std::vector<float> sem_in(HID, 0.f);
        for (const auto& s : sems) {
            std::memcpy(sem_in.data(), s.data(), HID * 4);
            if (!dec.set("enc", encbuf.data(), encbuf.size()) ||
                !dec.set("enc_mask4d", m4.data(), m4.size()) ||
                !dec.set("sem", sem_in.data(), sem_in.size()) ||
                !dec.set("tgt_mask3d", &tmask, 1))
                return false;
            for (int i = 0; i < NC; ++i)
                if (!dec.set("in_cache_" + std::to_string(i), dc[i].data(), DC_SIZE)) return false;
            if (!dec.run()) return false;
            std::vector<float> logits = dec.get("logits", VOCAB);
            if (logits.empty()) return false;
            for (int i = 0; i < NC; ++i)
                if (!dec.get("out_cache_" + std::to_string(i), dc[i].data(), DC_SIZE)) return false;
            ids.push_back(argmax(logits.data(), VOCAB));
            if (t_first < 0) t_first = now_ms() - ts;
        }
        const double te = now_ms();
        t_enc += tb - ta;
        t_pred += tc - tb;
        t_cif += td - tc;
        t_dec += te - td;

        if (!ids.empty()) {
            std::printf("[%5.2fs] %s\n", idx * 0.06, ids_to_text(ids, tokens).c_str());
            std::fflush(stdout);
        }
        ++updates;
        if (final) break;
    }

    const double total = now_ms() - ts;
    const double dur = static_cast<double>(wav.samples.size()) / 16000.0;
    std::printf("%s\n", ids_to_text(ids, tokens).c_str());
    if (verbose) {
        std::fprintf(stderr,
                     "[stream] load %.1f ms | encoder %.1f ms | predictor %.1f ms | cif %.1f ms | "
                     "decoder %.1f ms | first_text %.3f s | updates %d | total %.3f s | rtf %.3f | "
                     "tokens %zu\n",
                     t_load, t_enc, t_pred, t_cif, t_dec, (t_first < 0 ? total : t_first) / 1000.0,
                     updates, total / 1000.0, dur > 0 ? total / 1000.0 / dur : 0.0, ids.size());
    }
    std::fflush(nullptr);
    return true;
}

}  // namespace pf
