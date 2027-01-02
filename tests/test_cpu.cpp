// CPU unit tests: fp16 conversion, quantization, tokenizer, sampler, reference ops. No GPU needed.
#include <cstring>
#include <limits>
#include <stdexcept>

#include "test_util.h"
#include "tinf/cpu_ops.h"
#include "tinf/engine.h"
#include "tinf/half.h"
#include "tinf/quant.h"
#include "tinf/sampler.h"
#include "tinf/tokenizer.h"

using namespace tinf;

static float bits_to_float(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

static void test_half() {
    std::printf("[fp16]\n");
    int bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        uint16_t hb = (uint16_t)h;
        bool nan = ((hb >> 10) & 31) == 31 && (hb & 1023);
        if (nan) continue;
        if (float_to_half(half_to_float(hb)) != hb) ++bad;
    }
    TT_CHECK(bad == 0);
    TT_CHECK(float_to_half(1.0f) == 0x3C00);
    TT_CHECK(float_to_half(-2.0f) == 0xC000);
    TT_CHECK(float_to_half(65504.f) == 0x7BFF);
    TT_CHECK(float_to_half(65520.f) == 0x7C00);              // rounds to +inf
    TT_CHECK(float_to_half(1.0f + 1.0f / 2048) == 0x3C00);   // tie -> even
    TT_CHECK(float_to_half(1.0f + 3.0f / 2048) == 0x3C02);   // tie -> even (up)
    TT_CHECK(float_to_half(bits_to_float(0x33800000u)) == 0x0001);  // 2^-24, smallest subnormal
    TT_CHECK(float_to_half(bits_to_float(0x33000000u)) == 0x0000);  // 2^-25 tie -> 0
    TT_CHECK(float_to_half(bits_to_float(0x33400000u)) == 0x0001);  // 1.5 * 2^-25
    TT_CHECK(half_to_float(0x3555) > 0.333f && half_to_float(0x3555) < 0.3334f);
    std::printf("  exhaustive round trip + rounding cases     %s\n", bad == 0 ? "ok" : "FAIL");
}

static void test_quant() {
    std::printf("[quantization]\n");
    tt::Rng rng(1);
    const int rows = 37, cols = 256, group = 64;
    std::vector<float> w = rng.normals((size_t)rows * cols, 0.05f);
    for (Quant q : {Quant::F16, Quant::Q8, Quant::Q4}) {
        QuantizedMatrix qm = quantize(w.data(), rows, cols, q, group);
        QMatrix m = qm.view(rows, cols, q, group);
        double worst = 0.0;
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < cols / group; ++g) {
                float amax = 0.f;
                for (int i = 0; i < group; ++i) amax = std::fmax(amax, std::fabs(w[(size_t)r * cols + g * group + i]));
                for (int i = 0; i < group; ++i) {
                    int c = g * group + i;
                    double err = std::fabs(dequant_at(m, r, c) - w[(size_t)r * cols + c]);
                    double bound = q == Quant::F16 ? 1e-3 * amax : amax / (q == Quant::Q8 ? 127.0 : 7.0) * 0.5 * 1.01;
                    worst = std::fmax(worst, err / std::fmax(bound, 1e-12));
                }
            }
        std::printf("  %-4s max error / bound = %.3f\n", quant_name(q), worst);
        TT_CHECK(worst <= 1.0);

        // matvec vs naive dequantized product
        std::vector<float> x = rng.normals(cols), y(rows), ref(rows, 0.f);
        cpu::matvec(m, x.data(), y.data(), false);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) ref[r] += dequant_at(m, r, c) * x[c];
        tt::expect_close((std::string("matvec ") + quant_name(q)).c_str(), y.data(), ref.data(), rows, 1e-5);
    }
}

static TokenizerData make_tok() {
    // vocab: <unk> <s> </s> <0x00>..<0xFF>, then normal pieces
    TokenizerData d;
    d.bos = 1;
    d.eos = 2;
    d.unk = 0;
    d.add_prefix = true;
    auto add = [&](const std::string& s, uint8_t type) {
        d.pieces.push_back(s);
        d.types.push_back(type);
        return (int)d.pieces.size() - 1;
    };
    add("<unk>", TOK_CONTROL);
    add("<s>", TOK_CONTROL);
    add("</s>", TOK_CONTROL);
    for (int b = 0; b < 256; ++b) d.byte_ids[b] = add(std::string(1, (char)b), TOK_BYTE);
    const char* normal[] = {" ", "h", "e", "l", "o", "w", "r", "d", "he", "ll", "llo", "hello", " hello", " w", "or",
                            " wor", " world", "ld"};
    std::vector<int> ids;
    for (const char* s : normal) ids.push_back(add(s, TOK_NORMAL));
    auto id = [&](const std::string& s) {
        for (size_t i = 0; i < d.pieces.size(); ++i)
            if (d.types[i] == TOK_NORMAL && d.pieces[i] == s) return (int)i;
        return -1;
    };
    auto merge = [&](const std::string& a, const std::string& b) {
        d.merges.push_back(id(a));
        d.merges.push_back(id(b));
        d.merges.push_back(id(a + b));
    };
    merge("h", "e");      // rank 0
    merge("l", "l");      // rank 1
    merge("ll", "o");     // rank 2
    merge("he", "llo");   // rank 3
    merge(" ", "hello");  // rank 4
    merge(" ", "w");      // rank 5
    merge("o", "r");      // rank 6
    merge(" w", "or");    // rank 7
    merge("l", "d");      // rank 8
    merge(" wor", "ld");  // rank 9
    return d;
}

static void test_tokenizer() {
    std::printf("[tokenizer]\n");
    TokenizerData d = make_tok();
    Tokenizer tok(d);
    auto find = [&](const std::string& s) {
        for (size_t i = 0; i < d.pieces.size(); ++i)
            if (d.types[i] == TOK_NORMAL && d.pieces[i] == s) return (int)i;
        return -1;
    };
    std::vector<int> ids = tok.encode("hello world");
    TT_CHECK(ids.size() == 2);
    if (ids.size() == 2) {
        TT_CHECK(ids[0] == find(" hello"));
        TT_CHECK(ids[1] == find(" world"));
    }
    // no prefix
    ids = tok.encode("hello", false);
    TT_CHECK(ids.size() == 1 && ids[0] == find("hello"));
    // byte fallback for a character not in the vocab (U+00E9 = C3 A9)
    ids = tok.encode("h\xC3\xA9", false);
    TT_CHECK(ids.size() == 3 && ids[0] == find("h") && ids[1] == d.byte_ids[0xC3] && ids[2] == d.byte_ids[0xA9]);
    // decode round trip (BOS strips the leading space)
    ids = tok.encode("hello world");
    std::string text;
    int prev = tok.bos();
    for (int t : ids) {
        text += tok.decode(prev, t);
        prev = t;
    }
    TT_CHECK(text == "hello world");
    TT_CHECK(tok.decode(5, tok.eos()).empty());
    std::printf("  merges / byte fallback / decode              %s\n", tt::failures() ? "FAIL" : "ok");
}

template<class F>
static bool rejects_config(F check) {
    try {
        check();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

static void test_reserve_z() {
    // Compare the bounded state to a fresh scan of the last W IDs after every append.
    for (size_t window : {4, 64, 96, 128}) {
        ReserveZ bounded;
        std::vector<int> ids;
        for (size_t n = 1; n <= 260; ++n) {
            ids.push_back(int((n * 7 + n / 17) % 4));
            bounded.append(ids.back(), 3, window);
            const size_t start = n > window ? n - window : 0;
            for (bool linear : {true, false}) {
                const std::vector<float> raw(4, 0.f);
                auto expected = raw, actual = raw;
                for (size_t j = start + 3; j < n; ++j) {
                    size_t len = 0;
                    while (len < j - start && ids[j-len-1] == ids[n-len-1]) ++len;
                    if (len < 3) continue;
                    double scale = linear ? double(len) : std::pow(2., (len - 3) / 2.);
                    expected[ids[j]] = std::min(expected[ids[j]], float(-0.5 * scale));
                }
                bounded.penalize(raw.data(), actual, 0.5, linear);
                TT_CHECK(actual == expected);
            }
        }
    }
    SamplerConfig windowed;
    windowed.reserve_z = windowed.reserve_z_linear = true;
    windowed.min_repeat_length = 3;
    windowed.reserve_z_alpha = 0.5f;
    for (int invalid : {-1, 1, 3}) {
        windowed.reserve_z_window = invalid;
        TT_CHECK(rejects_config([&] { windowed.validate(); }));
    }
    for (int w : {0, 6, 7}) {
        windowed.reserve_z_window = w;
        windowed.temperature = 0;
        Sampler test(5, windowed);
        for (int t : {0,1,2,3,0,1,2}) test.accept_generated(t);
        const float raw[] = {0,0,0,2,1};
        TT_CHECK(test.sample(raw) == (w == 6 ? 3 : 4));
        test.begin_reply();
        TT_CHECK(!test.needs_logits());
    }
    // Check every prefix against an independent backward scan, including ties.
    for (size_t minimum : {1, 2, 3, 4, 6}) {
        ReserveZ z;
        std::vector<int> ids;
        unsigned seed = 11;
        for (size_t n = 1; n <= 128; ++n) {
            seed = 1664525u * seed + 1013904223u;
            ids.push_back(int(seed >> 30));
            z.append(ids.back(), minimum);
            const std::vector<float> raw = {-1, 0, 1, 2};
            auto expected = raw, actual = raw;
            for (size_t j = 1; j < n; ++j) {
                size_t len = 0;
                while (len < j && ids[j - len - 1] == ids[n - len - 1]) ++len;
                if (len >= minimum)
                    expected[ids[j]] = std::min(expected[ids[j]],
                        float(raw[ids[j]] - 0.5 * std::pow(2.0, (len - minimum) / 2.0)));
            }
            z.penalize(raw.data(), actual, 0.5);
            for (size_t k = 0; k < actual.size(); ++k) TT_CHECK(std::abs(actual[k] - expected[k]) < 1e-5f);
        }
    }
    SamplerConfig c;
    c.reserve_z = true;
    TT_CHECK(c.min_repeat_length == 4 && c.reserve_z_alpha == 1.0f);
    ReserveZ run;
    const float zero[] = {0};
    for (int len = 0; len <= 1024; ++len) {
        run.append(0, c.min_repeat_length);
        if (len > 20 && len != 1024) continue;
        std::vector<float> score(1, 0);
        run.penalize(zero, score, c.reserve_z_alpha);
        if (len < 4) TT_CHECK(score[0] == 0);
        else if (len == 1024) TT_CHECK(score[0] == -std::numeric_limits<float>::max());
        else TT_CHECK(score[0] == float(-std::pow(2., (len - 4) / 2.0)));
    }
    c.temperature = 0;
    Sampler s(5, c);
    const float logits[] = {0, 0, 0, 2, 1.875f};
    for (int id : {0,1,2,4,3}) s.accept(id);  // prompt only
    for (int id : {0,1,2,4}) s.accept_generated(id);
    TT_CHECK(!s.needs_logits());
    for (int id : {3,0,1,2}) s.accept_generated(id);
    TT_CHECK(!s.needs_logits());
    s.accept_generated(4);
    TT_CHECK(s.needs_logits() && s.sample(logits) == 4);
    TT_CHECK(logits[3] == 2 && s.sample(logits) == 4);
    s.begin_reply();
    TT_CHECK(!s.needs_logits() && s.sample(logits) == 3);
    // Lengths 4, 5 and 6 deduct 2 at most, not the sum.
    for (int i = 0; i < 7; ++i) s.accept_generated(3);
    const float overlap[] = {0, 0, 0, 4, 1.5f};
    TT_CHECK(s.needs_logits() && s.sample(overlap) == 3);
    s.reset_history();
    TT_CHECK(!s.needs_logits());
    TT_CHECK(rejects_config([&] { s.set_repeat_penalty(1.2f, 64); }));
    c.reserve_z_alpha = 0;
    Sampler off(5, c);
    for (int i = 0; i < 10; ++i) off.accept_generated(3);
    TT_CHECK(!off.needs_logits());
    c.reserve_z_alpha = -1;
    TT_CHECK(rejects_config([&] { c.validate(); }));
    c.reserve_z_alpha = 1;
    c.min_repeat_length = 0;
    TT_CHECK(rejects_config([&] { c.validate(); }));
}

static void test_semantic_punctuation() {
    struct Projection : Engine {
        Config cfg;
        int calls = 0;
        Projection() { cfg.dim = 2; cfg.vocab_size = 3; }
        void forward(int, int) override {}
        const float* logits() override { return nullptr; }
        const float* hidden_state() override { return nullptr; }
        int argmax() override { return 0; }
        int context_length() const override { return 256; }
        size_t weight_bytes_per_token() const override { return 0; }
        std::string name() const override { return "projection"; }
        const Config& config() const override { return cfg; }
        void project_hidden(const float* d, float* out) override {
            ++calls;
            TT_CHECK(std::abs(d[0] - 0.5f) < 1e-5 && std::abs(d[1] + 0.5f) < 1e-5);
            out[0] = d[0]; out[1] = 10; out[2] = d[1];
        }
    } engine;
    SamplerConfig c;
    c.semantic_punctuation = true;
    c.top_k = 1;
    Sampler s(3, c);
    auto& h = *s.punctuation();
    h.classify_candidate(0, "word.");
    h.classify_candidate(1, u8"。");
    const float x[] = {1,0}, y[] = {0,1}, logits[] = {2,1.8f,1.7f};
    for (int i = 0; i < 11; ++i) h.append(x, 2, "a");
    for (auto byte : {"\xe3","\x80","\x82"}) h.append(x, 2, byte);
    h.append(x, 2, "!");
    for (int i = 0; i < 36; ++i) h.append(y, 2, "b");
    for (int i = 0; i < 5; ++i) h.append(x, 2, "a");
    TT_CHECK(s.sample(logits, &engine) == 0 && engine.calls == 0);
    h.append(x, 2, "a");
    TT_CHECK(s.sample(logits, &engine) == 1 && engine.calls == 1);
    TT_CHECK(logits[0] == 2 && s.effective_top_k() == 1);
    s.begin_reply();
    for (int i = 0; i < 18; ++i) h.append(x, 2, "x.");
    TT_CHECK(s.sample(logits, &engine) == 0 && engine.calls == 1);
    for (int n : {27, 28, 32, 35}) {
        s.begin_reply();
        for (int i = 0; i < 12; ++i) h.append(x, 2, "x.");
        for (int i = 1; i < n; ++i) h.append(y, 2, "y");
        h.append(y, 2, ".");
        // Below 28, the extra punctuation stays in the y segment. Otherwise it
        // starts the next segment, reaching the six-token gate one token sooner.
        h.append(n < 28 ? y : x, 2, "!");
        for (int i = 0; i < 5; ++i) h.append(x, 2, "x");
        TT_CHECK(s.sample(logits, &engine) == (n < 28 ? 0 : 1));
    }
    c.temperature = 0.f;
    Sampler greedy(3, c);
    TT_CHECK(greedy.needs_logits());
    TT_CHECK(greedy.sample(logits, &engine) == 0);
    c.semantic_threshold = 1.f;
    TT_CHECK(rejects_config([&] { c.validate(); }));
    c.semantic_threshold = 0.9f;
    c.semantic_sentence_min = 29;
    TT_CHECK(rejects_config([&] { c.validate(); }));
}

static void test_independent_sampling() {
    const float logits[] = {1.f, 2.f, 1.9f, 0.f};
    SamplerConfig c;
    c.top_k = -1;
    TT_CHECK(rejects_config([&] { c.validate(); }));
    for (int k : {0, 1, 2, 8}) {
        c.top_k = k;
        for (float p : {0.f, 0.9f}) {
            c.top_p = p;
            for (float m : {0.f, 0.05f}) {
                c.min_p = m;
                Sampler s(4, c);
                TT_CHECK(s.effective_top_k() == (k == 0 || k >= 4 ? 4 : k));
                for (int i = 0; i < 64; ++i) {
                    int id = s.sample(logits);
                    if (k == 1) TT_CHECK(id == 1);
                    if (k == 2) TT_CHECK(id == 1 || id == 2);
                }
            }
        }
    }
}

static void test_sampler() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    SamplerConfig cfg;
    cfg.validate();
    TT_CHECK(rejects_config([] { Sampler s(-1, 1.f, 1.f, 1); }));
    TT_CHECK(rejects_config([] { Sampler s(0, 1.f, 1.f, 1); }));
    for (float value : {-1.f, nan, inf}) {
        TT_CHECK(rejects_config([&] { Sampler s(4, value, 1.f, 1); }));
    }
    Sampler checked(4, 1.f, 0.f, 1);
    checked.set_min_p(1.f);
    for (float value : {-0.1f, 2.f, nan, inf}) {
        cfg.top_p = value;
        TT_CHECK(rejects_config([&] { cfg.validate(); }));
        TT_CHECK(rejects_config([&] { checked.set_min_p(value); }));
    }
    for (float value : {-1.f, 0.f, nan, inf})
        TT_CHECK(rejects_config([&] { checked.set_repeat_penalty(value, 1); }));
    TT_CHECK(rejects_config([&] { checked.set_repeat_penalty(1.f, -1); }));
    checked.set_repeat_penalty(2.f, 0);
    const float scores[] = {10.f, 0.f, -10.f, -20.f};
    TT_CHECK(checked.sample(scores) == 0);
    Sampler single(1, SamplerConfig{});
    TT_CHECK(single.sample(scores) == 0);
    Sampler small_p(4, 1.f, 0.01f, 1);
    const float tied[] = {0.f, 0.f, 0.f, 0.f};
    TT_CHECK(small_p.sample(tied) == 0);

    std::printf("[sampler]\n");
    std::vector<float> logits(100, 0.f);
    logits[42] = 10.f;
    Sampler greedy(100, 0.f, 0.9f, 1);
    TT_CHECK(greedy.sample(logits.data()) == 42);
    Sampler nucleus(100, 1.0f, 0.5f, 7);
    int hits = 0;
    for (int i = 0; i < 200; ++i) hits += nucleus.sample(logits.data()) == 42;
    TT_CHECK(hits == 200);  // p(42) ~ 0.995 > top_p -> nucleus is {42}
    std::vector<float> flat(4, 0.f);
    Sampler s(4, 1.0f, 1.0f, 3);
    int counts[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4000; ++i) counts[s.sample(flat.data())]++;
    for (int c : counts) TT_CHECK(c > 850 && c < 1150);
    // min-p 0.5: p = {0.4, 0.3, 0.2, 0.1} -> only tokens 0 and 1 survive (0.3 >= 0.5 * 0.4)
    std::vector<float> lp = {std::log(0.4f), std::log(0.3f), std::log(0.2f), std::log(0.1f)};
    Sampler mp(4, 1.0f, 1.0f, 11);
    mp.set_min_p(0.5f);
    int mc[4] = {0, 0, 0, 0};
    for (int i = 0; i < 7000; ++i) mc[mp.sample(lp.data())]++;
    TT_CHECK(mc[2] == 0 && mc[3] == 0);
    TT_CHECK(mc[0] > 3700 && mc[0] < 4300);  // 4/7 of 7000 = 4000
    std::printf("  greedy / nucleus / uniform / min-p           %s\n", tt::failures() ? "FAIL" : "ok");
    // repetition penalty: greedy picks token 0 until it is in the window, then token 1
    std::vector<float> rl = {2.0f, 1.5f, -1.0f, -3.0f};
    Sampler rp(4, 0.f, 1.0f, 1);
    rp.set_repeat_penalty(1.5f, 2);
    TT_CHECK(rp.needs_logits());
    TT_CHECK(rp.sample(rl.data()) == 0);
    rp.accept(0);
    TT_CHECK(rp.sample(rl.data()) == 1);  // 2.0 / 1.5 = 1.33 < 1.5
    rp.accept(1);
    rp.accept(1);  // window of 2 now holds {1, 1}: token 0 is free again
    TT_CHECK(rp.sample(rl.data()) == 0);
    rp.reset_history();
    rp.accept(0);
    rp.accept(1);  // both penalised: 1.33 vs 1.0 -> 0
    TT_CHECK(rp.sample(rl.data()) == 0);
    TT_CHECK(rl[0] == 2.0f);  // caller's logits are not modified
    Sampler off(4, 0.f, 1.0f, 1);
    off.set_repeat_penalty(1.0f, 64);
    TT_CHECK(!off.needs_logits());
    std::printf("  repetition penalty                           %s\n", tt::failures() ? "FAIL" : "ok");
}

static void test_ops() {
    std::printf("[reference ops]\n");
    tt::Rng rng(5);
    // rope: pos 0 is identity, rotation preserves pair norms
    std::vector<float> x = rng.normals(4 * 64), y = x;
    cpu::rope(y.data(), 4, 64, 0, 10000.f);
    tt::expect_close("rope pos=0 identity", y.data(), x.data(), x.size(), 0.0);
    y = x;
    cpu::rope(y.data(), 4, 64, 123, 10000.f);
    double dn = 0;
    for (int h = 0; h < 4; ++h)
        for (int i = 0; i < 32; ++i) {
            const float* a = &x[h * 64];
            const float* b = &y[h * 64];
            dn = std::fmax(dn, std::fabs(std::hypot(a[i], a[i + 32]) - std::hypot(b[i], b[i + 32])));
        }
    TT_CHECK(dn < 1e-5);
    // attention at pos 0 returns v0
    const int H = 4, KV = 2, D = 64;
    std::vector<float> q = rng.normals(H * D), out(H * D), expect(H * D);
    std::vector<uint16_t> kc(KV * D), vc(KV * D);
    for (int i = 0; i < KV * D; ++i) {
        kc[i] = float_to_half(rng.normal());
        vc[i] = float_to_half(rng.normal());
    }
    cpu::attention(out.data(), q.data(), kc.data(), vc.data(), 0, H, KV, D);
    for (int h = 0; h < H; ++h)
        for (int d = 0; d < D; ++d) expect[h * D + d] = half_to_float(vc[(h / (H / KV)) * D + d]);
    tt::expect_close("attention pos=0 == v", out.data(), expect.data(), out.size(), 1e-6);
}

int main() {
    test_half();
    test_quant();
    test_tokenizer();
    test_sampler();
    test_reserve_z();
    test_independent_sampling();
    test_semantic_punctuation();
    test_ops();
    return tt::finish("tinf_cpu_tests");
}
