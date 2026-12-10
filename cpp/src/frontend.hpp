#pragma once
// Kaldi fbank (80 mel, 25/10 ms, hamming, dither=0) + LFR(7,6) + CMVN.
// LFR/tail padding follows FunASR WavFrontend.apply_lfr exactly.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "kaldi-native-fbank/csrc/online-feature.h"

namespace pf {

class Frontend {
public:
    static constexpr int kMels = 80;
    static constexpr int kLfrM = 7;
    static constexpr int kLfrN = 6;
    static constexpr int kDim = kMels * kLfrM;  // 560

    bool load_cmvn(const std::string& path) {
        std::ifstream f(path);
        if (!f) {
            std::fprintf(stderr, "cannot open cmvn %s\n", path.c_str());
            return false;
        }
        std::vector<std::string> lines;
        std::string line;
        while (std::getline(f, line)) {
            if (line.find_first_not_of(" \t\r\n") != std::string::npos) lines.push_back(line);
        }
        means_.clear();
        vars_.clear();
        for (size_t i = 0; i < lines.size(); ++i) {
            std::istringstream ss(lines[i]);
            std::vector<std::string> t;
            std::string w;
            while (ss >> w) t.push_back(w);
            if (t.empty()) continue;
            if (t[0] == "<AddShift>" && i + 1 < lines.size()) {
                std::istringstream s2(lines[i + 1]);
                std::vector<std::string> t2;
                while (s2 >> w) t2.push_back(w);
                if (!t2.empty() && t2[0] == "<LearnRateCoef>" && t2.size() > 4) {
                    for (size_t k = 3; k + 1 < t2.size(); ++k)
                        means_.push_back(std::stof(t2[k]));
                }
            } else if (t[0] == "<Rescale>" && i + 1 < lines.size()) {
                std::istringstream s2(lines[i + 1]);
                std::vector<std::string> t2;
                while (s2 >> w) t2.push_back(w);
                if (!t2.empty() && t2[0] == "<LearnRateCoef>" && t2.size() > 4) {
                    for (size_t k = 3; k + 1 < t2.size(); ++k) vars_.push_back(std::stof(t2[k]));
                }
            }
        }
        if (means_.size() < kDim || vars_.size() < kDim) {
            std::fprintf(stderr, "cmvn parse failed: %zu means, %zu vars\n", means_.size(),
                         vars_.size());
            return false;
        }
        means_.resize(kDim);
        vars_.resize(kDim);
        return true;
    }

    // wav in [-1,1] @16k mono -> lfr frames (T_lfr x 560), CMVN applied.
    bool compute(const std::vector<float>& wav, std::vector<float>& lfr, int& frames) {
        knf::FbankOptions opts;
        opts.frame_opts.dither = 0.0f;
        opts.frame_opts.snip_edges = true;
        opts.frame_opts.samp_freq = 16000.0f;
        opts.frame_opts.frame_shift_ms = 10.0f;
        opts.frame_opts.frame_length_ms = 25.0f;
        opts.frame_opts.remove_dc_offset = true;
        opts.frame_opts.window_type = "hamming";
        opts.frame_opts.preemph_coeff = 0.97f;
        opts.mel_opts.num_bins = kMels;
        opts.mel_opts.low_freq = 20.0f;
        opts.mel_opts.high_freq = 0.0f;
        opts.mel_opts.is_librosa = false;
        opts.use_energy = false;
        opts.use_log_fbank = true;
        opts.use_power = true;

        knf::OnlineFbank fbank(opts);
        std::vector<float> scaled(wav.size());
        for (size_t i = 0; i < wav.size(); ++i) scaled[i] = wav[i] * 32768.0f;
        fbank.AcceptWaveform(16000.0f, scaled.data(), static_cast<int32_t>(scaled.size()));
        fbank.InputFinished();
        const int n = fbank.NumFramesReady();
        if (n <= 0) {
            lfr.clear();
            frames = 0;
            return true;
        }

        const int T0 = n;
        const int T_lfr = static_cast<int>(std::ceil(double(T0) / kLfrN));
        const int T = T0 + (kLfrM - 1) / 2;  // left padding 3
        const int last_idx = (T - kLfrM) / kLfrN + 1;
        int num_padding = kLfrM - (T - last_idx * kLfrN);
        int tail = 0;
        if (num_padding > 0) {
            double v = (2.0 * kLfrM - 2.0 * T + (T_lfr - 1 + last_idx) * kLfrN) / 2.0 *
                       (T_lfr - last_idx);
            tail = static_cast<int>(v);
        }
        const int total = T + tail;
        std::vector<int> idx(total, 0);
        for (int i = 0; i < total; ++i) {
            int src = i - 3;
            if (src < 0) src = 0;
            if (src >= T0) src = T0 - 1;
            idx[i] = src;
        }
        lfr.assign(static_cast<size_t>(T_lfr) * kDim, 0.f);
        for (int j = 0; j < T_lfr; ++j) {
            float* row = lfr.data() + static_cast<size_t>(j) * kDim;
            for (int w = 0; w < kLfrM; ++w) {
                const float* mel = fbank.GetFrame(idx[j * kLfrN + w]);
                for (int d = 0; d < kMels; ++d)
                    row[w * kMels + d] = (mel[d] + means_[w * kMels + d]) * vars_[w * kMels + d];
            }
        }
        frames = T_lfr;
        return true;
    }

private:
    std::vector<float> means_, vars_;
};

}  // namespace pf
