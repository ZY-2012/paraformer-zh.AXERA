// Paraformer-zh C++ runtime (AX650 NPU3 / AX8860 NPU4), offline + incremental streaming.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ax_runner.hpp"
#include "cif.hpp"
#include "frontend.hpp"
#include "stream.hpp"
#include "tokens.hpp"
#include "wav.hpp"

using namespace pf;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static bool file_exists(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

struct Result {
    std::string text;
    int n = 0, tn = 0;
    double feat = 0, enc = 0, pred = 0, cif = 0, dec = 0, decode = 0, total = 0;
};

static Result transcribe(const std::vector<float>& samples, Frontend& fe, AxModel& enc_m,
                         AxModel& pred_m, AxModel& dec_m,
                         const std::vector<std::string>& tokens, int T, int N) {
    Result r;
    const double t0 = now_ms();
    std::vector<float> lfr;
    int nframes = 0;
    if (!fe.compute(samples, lfr, nframes)) return r;
    r.feat = now_ms() - t0;
    if (nframes > T) {
        std::fprintf(stderr, "audio too long: %d LFR frames > T=%d (%.1f s)\n", nframes, T,
                     T * 0.06);
        return r;
    }
    const int n = nframes;
    r.n = n;

    std::vector<float> speech(static_cast<size_t>(T) * Frontend::kDim, 0.f);
    if (n > 0) std::memcpy(speech.data(), lfr.data(), static_cast<size_t>(n) * Frontend::kDim * 4);
    std::vector<float> m3(T, 0.f), m4(T, 0.f);
    for (int i = 0; i < T; ++i) {
        m3[i] = (i < n) ? 1.f : 0.f;
        m4[i] = (i < n) ? 0.f : -10000.f;
    }

    const double t1 = now_ms();
    if (!enc_m.set("speech", speech.data(), speech.size()) ||
        !enc_m.set("mask3d", m3.data(), m3.size()) || !enc_m.set("mask4d", m4.data(), m4.size()) ||
        !enc_m.run())
        return r;
    std::vector<float> enc = enc_m.get("enc", static_cast<size_t>(T) * 512);
    if (enc.empty()) return r;
    const double t2 = now_ms();

    if (!pred_m.set("enc", enc.data(), enc.size()) || !pred_m.set("mask", m3.data(), m3.size()) ||
        !pred_m.run())
        return r;
    std::vector<float> alpha = pred_m.get("alpha", static_cast<size_t>(T));
    if (alpha.empty()) return r;
    const double t3 = now_ms();

    std::vector<float> sem;
    const int tn = cif_frames(alpha, enc, T, 512, n, N, sem);
    r.tn = tn;
    const double t4 = now_ms();

    std::vector<float> sem_pad(static_cast<size_t>(N) * 512, 0.f);
    if (tn > 0) std::memcpy(sem_pad.data(), sem.data(), static_cast<size_t>(tn) * 512 * 4);
    std::vector<float> tmask(N, 0.f);
    for (int i = 0; i < (tn > 0 ? tn : 1); ++i) tmask[i] = 1.f;

    if (!dec_m.set("enc", enc.data(), enc.size()) || !dec_m.set("enc_mask4d", m4.data(), m4.size()) ||
        !dec_m.set("sem", sem_pad.data(), sem_pad.size()) ||
        !dec_m.set("tgt_mask3d", tmask.data(), tmask.size()) || !dec_m.run())
        return r;
    std::vector<float> logits = dec_m.get("logits", static_cast<size_t>(N) * 8404);
    if (logits.empty() && tn > 0) return r;
    const double t5 = now_ms();

    std::vector<int> ids;
    ids.reserve(static_cast<size_t>(tn));
    for (int t = 0; t < tn; ++t) {
        const float* row = logits.data() + static_cast<size_t>(t) * 8404;
        int best = 0;
        float bv = row[0];
        for (int v = 1; v < 8404; ++v) {
            if (row[v] > bv) { bv = row[v]; best = v; }
        }
        ids.push_back(best);
    }
    r.decode = now_ms() - t5;
    r.text = ids_to_text(ids, tokens);
    r.enc = t2 - t1;
    r.pred = t3 - t2;
    r.cif = t4 - t3;
    r.dec = t5 - t4;
    r.total = now_ms() - t0;
    return r;
}

int main(int argc, char** argv) {
    std::string models_dir, wav_path, tokens_path, cmvn_path;
    int T = 300, N = 256;
    bool verbose = false, stream = false;
    int step_ms = 600;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--models-dir") models_dir = next();
        else if (a == "--wav") wav_path = next();
        else if (a == "--tokens") tokens_path = next();
        else if (a == "--cmvn") cmvn_path = next();
        else if (a == "--T") T = std::atoi(next().c_str());
        else if (a == "--N") N = std::atoi(next().c_str());
        else if (a == "--verbose") verbose = true;
        else if (a == "--stream") stream = true;
        else if (a == "--step-ms") step_ms = std::atoi(next().c_str());
        else if (a == "-h" || a == "--help") {
            std::printf(
                "usage: %s --models-dir DIR --wav FILE [--tokens tokens.json] "
                "[--cmvn am.mvn] [--T 300] [--N 256] [--stream] [--step-ms 600] [--verbose]\n",
                argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown arg %s\n", a.c_str());
            return 2;
        }
    }
    if (models_dir.empty() || wav_path.empty()) {
        std::fprintf(stderr, "--models-dir and --wav are required\n");
        return 2;
    }
    if (tokens_path.empty()) {
        for (const std::string& c : {models_dir + "/../assets/tokens.json",
                                     models_dir + "/assets/tokens.json",
                                     models_dir + "/tokens.json"})
            if (file_exists(c)) { tokens_path = c; break; }
    }
    if (cmvn_path.empty()) {
        for (const std::string& c : {models_dir + "/../assets/am.mvn",
                                     models_dir + "/assets/am.mvn",
                                     models_dir + "/am.mvn"})
            if (file_exists(c)) { cmvn_path = c; break; }
    }
    if (tokens_path.empty() || cmvn_path.empty()) {
        std::fprintf(stderr, "tokens/cmvn not found (use --tokens/--cmvn)\n");
        return 2;
    }

    std::vector<std::string> tokens;
    if (!load_tokens(tokens_path, tokens)) return 3;
    Frontend fe;
    if (!fe.load_cmvn(cmvn_path)) return 3;

    Wav wav;
    if (!read_wav(wav_path, wav)) return 3;

    // True chunk-state streaming models (5 encoder subgraphs + K=1 decoder).
    if (file_exists(models_dir + "/encoder_g0.axmodel")) {
        if (!run_state_stream(models_dir, wav, fe, tokens, verbose)) return 5;
        return 0;
    }

    AxModel enc_m, pred_m, dec_m;
    const double tl0 = now_ms();
    if (!enc_m.load(models_dir + "/encoder_T" + std::to_string(T) + ".axmodel")) return 4;
    if (!pred_m.load(models_dir + "/predictor_T" + std::to_string(T) + ".axmodel")) return 4;
    if (!dec_m.load(models_dir + "/decoder_T" + std::to_string(T) + "_N" + std::to_string(N) +
                    ".axmodel")) return 4;
    const double t_load = now_ms() - tl0;

    if (!stream) {
        Result r = transcribe(wav.samples, fe, enc_m, pred_m, dec_m, tokens, T, N);
        std::printf("%s\n", r.text.c_str());
        if (verbose) {
            std::fprintf(stderr,
                         "[time] load %.1f ms | feat %.1f ms | encoder %.1f ms | "
                         "predictor %.1f ms | cif %.1f ms | decoder %.1f ms | decode %.1f ms | "
                         "total %.1f ms | n=%d tokens=%d\n",
                         t_load, r.feat, r.enc, r.pred, r.cif, r.dec, r.decode, r.total, r.n,
                         r.tn);
        }
        std::fflush(nullptr);
        return 0;
    }

    // Incremental streaming: re-decode the growing prefix every step (text is replaced).
    const int step = std::max(1, 16000 * step_ms / 1000);
    const int total_samples = static_cast<int>(wav.samples.size());
    const double ts = now_ms();
    double first = -1;
    int updates = 0;
    Result last;
    for (int end = step; end < total_samples; end += step) {
        std::vector<float> prefix(wav.samples.begin(), wav.samples.begin() + end);
        Result r = transcribe(prefix, fe, enc_m, pred_m, dec_m, tokens, T, N);
        ++updates;
        if (first < 0) first = now_ms() - ts;
        last = r;
        std::printf("[%5.2fs] %s\n", end / 16000.0, r.text.c_str());
        std::fflush(stdout);
    }
    Result rf = transcribe(wav.samples, fe, enc_m, pred_m, dec_m, tokens, T, N);
    ++updates;
    if (first < 0) first = now_ms() - ts;
    last = rf;
    std::printf("[%5.2fs] %s\n", total_samples / 16000.0, rf.text.c_str());
    if (verbose) {
        double total = now_ms() - ts;
        std::fprintf(stderr,
                     "[stream] load %.1f ms | step %d ms | first_text %.3f s | updates %d | "
                     "total %.3f s | rtf %.3f\n",
                     t_load, step_ms, first / 1000.0, updates, total / 1000.0,
                     total / 1000.0 / (total_samples / 16000.0));
    }
    (void)last;
    std::fflush(nullptr);
    return 0;
}
