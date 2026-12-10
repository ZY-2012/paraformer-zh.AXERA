#pragma once
// tokens.json (JSON string array) parser + FunASR-style text postprocess.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace pf {

inline void utf8_append(std::string& s, uint32_t cp) {
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

inline bool load_tokens(const std::string& path, std::vector<std::string>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open tokens %s\n", path.c_str());
        return false;
    }
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t p = s.find('[');
    if (p == std::string::npos) return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t' ||
                                s[p] == ','))
            ++p;
        if (p >= s.size() || s[p] == ']') break;
        if (s[p] != '"') return false;
        ++p;
        std::string t;
        while (p < s.size() && s[p] != '"') {
            char c = s[p++];
            if (c != '\\') {
                t.push_back(c);
                continue;
            }
            if (p >= s.size()) break;
            char e = s[p++];
            switch (e) {
                case '"': t.push_back('"'); break;
                case '\\': t.push_back('\\'); break;
                case '/': t.push_back('/'); break;
                case 'b': t.push_back('\b'); break;
                case 'f': t.push_back('\f'); break;
                case 'n': t.push_back('\n'); break;
                case 'r': t.push_back('\r'); break;
                case 't': t.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    for (int k = 0; k < 4 && p < s.size(); ++k) {
                        char h = s[p++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= uint32_t(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= uint32_t(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= uint32_t(h - 'A' + 10);
                    }
                    utf8_append(t, cp);
                    break;
                }
                default: t.push_back(e); break;
            }
        }
        if (p < s.size() && s[p] == '"') ++p;
        out.push_back(std::move(t));
    }
    return !out.empty();
}

inline bool is_ascii_alpha_tok(const std::string& t) {
    if (t.empty()) return false;
    for (char c : t)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '\'')) return false;
    return true;
}

// FunASR sentence_postprocess, simplified for batch argmax output.
inline std::string ids_to_text(const std::vector<int>& ids, const std::vector<std::string>& tokens) {
    std::string res, word;
    auto flush = [&]() {
        if (word.empty()) return;
        if (!res.empty() && is_ascii_alpha_tok(word)) res.push_back(' ');
        res += word;
        word.clear();
    };
    for (int id : ids) {
        if (id < 0 || id >= static_cast<int>(tokens.size())) continue;
        if (id == 0 || id == 1 || id == 2) continue;
        const std::string& t = tokens[id];
        if (t == "<s>" || t == "</s>" || t == "<unk>" || t == "<OOV>") continue;
        size_t at = t.find("@@");
        if (at != std::string::npos) {
            word += t.substr(0, at);
            continue;
        }
        if (!word.empty()) {
            word += t;
            flush();
            continue;
        }
        if (is_ascii_alpha_tok(t)) {
            if (!res.empty()) res.push_back(' ');
            res += t;
        } else {
            res += t;
        }
    }
    flush();
    return res;
}

}  // namespace pf
