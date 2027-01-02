// tinyinfer - token sampling (greedy / temperature + nucleus + min-p)
#pragma once

#include <cstdint>
#include <vector>
#include <memory>
#include "tinf/semantic_punctuation.h"
#include "tinf/reserve_z.h"

namespace tinf {

struct SamplerConfig {
    float temperature = 0.7f;
    float top_p = 0.9f;
    float min_p = 0.f;
    float repeat_penalty = 1.f;
    int repeat_last_n = 64;
    uint64_t seed = 0;
    bool semantic_repeat = false;
    int semantic_token_num = 16;
    int semantic_min_tokens = 4;
    float semantic_decrease = 0.8f;
    float semantic_threshold = 0.9f;
    float semantic_strength = 1.f;
    int top_k = 40;  // Base K for semantic sampling only.
    bool semantic_punctuation = false;
    int semantic_sentence_min = 12;
    int semantic_max_tokens = 32;
    int semantic_tolerance = 4;
    float semantic_penalty_beta = 1.f;
    bool reserve_z = false;
    float reserve_z_alpha = 0.5f;
    int min_repeat_length = 3;

    void validate() const;
};

class Sampler {
public:
    Sampler(int vocab_size, const SamplerConfig& config);
    Sampler(int vocab_size, float temperature, float top_p, uint64_t seed);
    bool greedy() const { return config_.temperature <= 0.f; }
    // min-p: drop tokens whose probability is below min_p * p(most likely token). 0 disables it.
    void set_min_p(float min_p);
    // repetition penalty over the last `last_n` tokens (llama.cpp style). penalty 1 or last_n 0 disables it.
    void set_repeat_penalty(float penalty, int last_n);
    // record a token (prompt or generated) for the repetition penalty
    void accept(int token);
    void accept_generated(int token);
    void begin_reply();
    void reset_history() { history_.clear(); begin_reply(); }
    bool semantic_enabled() const { return config_.semantic_repeat || config_.semantic_punctuation; }
    SemanticPunctuation* punctuation() { return punctuation_.get(); }
    void reset_semantic();
    void accept_hidden(const float* hidden, int dim);
    double semantic_scale() const { return scale_; }
    int effective_top_k() const;
    // false when the engine's on-device argmax gives the same answer as sample()
    bool needs_logits() const { return !greedy() || penalty_active() || reserve_z_.active(); }
    int sample(const float* logits, Engine* engine = nullptr);

private:
    float next_float();  // [0, 1)
    bool penalty_active() const { return config_.repeat_penalty != 1.f && config_.repeat_last_n > 0; }
    int vocab_;
    SamplerConfig config_;
    std::unique_ptr<SemanticPunctuation> punctuation_;
    std::vector<int> history_;
    ReserveZ reserve_z_;
    std::vector<float> segment_, completed_;
    std::vector<double> norms_;
    int segment_tokens_ = 0;
    double scale_ = 1.0;
    std::vector<float> penalized_;
    std::vector<uint8_t> seen_;
    uint64_t state_;
    std::vector<float> probs_;
    std::vector<int> idx_;
};

int argmax(const float* x, int n);

}  // namespace tinf
