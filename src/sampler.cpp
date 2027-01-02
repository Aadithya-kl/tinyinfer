#include "tinf/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace tinf {

int argmax(const float* x, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (x[i] > x[best]) best = i;
    return best;
}

void SamplerConfig::validate() const {
    if (!std::isfinite(temperature) || temperature < 0.f)
        throw std::invalid_argument("--temperature must be finite and >= 0");
    if (!std::isfinite(top_p) || top_p < 0.f || top_p > 1.f)
        throw std::invalid_argument("--top-p must be in [0, 1]");
    if (!std::isfinite(min_p) || min_p < 0.f || min_p > 1.f)
        throw std::invalid_argument("--min-p must be in [0, 1]");
    if (!std::isfinite(repeat_penalty) || repeat_penalty <= 0.f)
        throw std::invalid_argument("--repeat-penalty must be finite and > 0");
    if (repeat_last_n < 0)
        throw std::invalid_argument("--repeat-last-n must be >= 0");
    if (reserve_z && repeat_penalty != 1.f && repeat_last_n > 0)
        throw std::invalid_argument("--reserve-z and active --repeat-penalty are mutually exclusive");
    if (!std::isfinite(reserve_z_alpha) || reserve_z_alpha < 0)
        throw std::invalid_argument("--reserve-z-alpha must be finite and >= 0");
    if (min_repeat_length < 1)
        throw std::invalid_argument("--min-repeat-length must be positive");
    if (reserve_z_window < 0 || (reserve_z_window && reserve_z_window <= min_repeat_length))
        throw std::invalid_argument("--reserve-z-window must be 0 or greater than --min-repeat-length");
    if (top_k < 0) throw std::invalid_argument("--top-k must be >= 0");
    if (semantic_tolerance < 0 || semantic_max_tokens < semantic_tolerance ||
        semantic_sentence_min <= 0 || semantic_sentence_min > semantic_max_tokens - semantic_tolerance)
        throw std::invalid_argument("require 1 <= --semantic-min-tokens <= --semantic-max-tokens - --semantic-tolerance");
    if (!std::isfinite(semantic_penalty_beta) || semantic_penalty_beta < 0)
        throw std::invalid_argument("--semantic-penalty-beta must be finite and >= 0");
    if (!std::isfinite(semantic_decrease) || semantic_decrease < 0 || semantic_decrease > 1)
        throw std::invalid_argument("--semantic-decrease must be in [0, 1]");
    if (!std::isfinite(semantic_threshold) || semantic_threshold < -1 || semantic_threshold >= 1)
        throw std::invalid_argument("--semantic-threshold must be in [-1, 1)");
}

Sampler::Sampler(int vocab_size, float temperature, float top_p, uint64_t seed)
    : Sampler(vocab_size, SamplerConfig{temperature, top_p, 0.f, 1.f, 64, seed}) {}

Sampler::Sampler(int vocab_size, const SamplerConfig& config)
    : vocab_(vocab_size), config_(config), state_(config.seed ? config.seed : 0x9E3779B97F4A7C15ull) {
    if (vocab_size <= 0) throw std::invalid_argument("vocab_size must be > 0");
    config_.validate();
    probs_.resize(vocab_);
    idx_.resize(vocab_);
    if (config_.semantic_punctuation)
        punctuation_ = std::make_unique<SemanticPunctuation>(config_, vocab_);
    if (punctuation_ || penalty_active() || (config_.reserve_z && config_.reserve_z_alpha > 0))
        penalized_.resize(vocab_);
    if (penalty_active()) seen_.resize(vocab_);
}

float Sampler::next_float() {  // xorshift64*
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    uint64_t r = state_ * 0x2545F4914F6CDD1Dull;
    return (float)(r >> 40) / 16777216.0f;
}

void Sampler::set_min_p(float min_p) {
    auto next = config_;
    next.min_p = min_p;
    next.validate();
    config_ = next;
}

void Sampler::set_repeat_penalty(float penalty, int last_n) {
    auto next = config_;
    next.repeat_penalty = penalty;
    next.repeat_last_n = last_n;
    next.validate();
    if (penalty != 1.f && last_n > 0) {
        penalized_.resize(vocab_);
        seen_.resize(vocab_);
    }
    config_ = next;
}

void Sampler::accept(int token) {
    if (!penalty_active()) return;
    history_.push_back(token);
    if (history_.size() > 2 * static_cast<size_t>(config_.repeat_last_n))  // trim in batches
        history_.erase(history_.begin(), history_.end() - config_.repeat_last_n);
}

void Sampler::accept_generated(int token) {
    if (config_.reserve_z && config_.reserve_z_alpha > 0) {
        if (token < 0 || token >= vocab_) throw std::out_of_range("invalid generated token");
        reserve_z_.append(token, config_.min_repeat_length, config_.reserve_z_window);
    } else {
        accept(token);
    }
}

void Sampler::begin_reply() {
    reserve_z_.reset();
    if (punctuation_) punctuation_->clear();
}
int Sampler::effective_top_k() const {
    return config_.top_k == 0 ? vocab_ : std::min(config_.top_k, vocab_);
}

int Sampler::sample(const float* logits, Engine* engine) {
    if (reserve_z_.active() || punctuation_ || (penalty_active() && !history_.empty())) {
        std::copy(logits, logits + vocab_, penalized_.begin());
        if (reserve_z_.active())
            reserve_z_.penalize(logits, penalized_, config_.reserve_z_alpha, config_.reserve_z_linear);
        logits = penalized_.data();
    }
    if (penalty_active() && !history_.empty()) {
        const size_t n = std::min(history_.size(), (size_t)config_.repeat_last_n);
        for (size_t i = history_.size() - n; i < history_.size(); ++i) {
            const int t = history_[i];
            if (t < 0 || t >= vocab_ || seen_[t]) continue;
            seen_[t] = 1;  // each distinct token is penalised once
            float& l = penalized_[t];
            l = l > 0.f ? l / config_.repeat_penalty : l * config_.repeat_penalty;
        }
        for (size_t i = history_.size() - n; i < history_.size(); ++i)
            if (history_[i] >= 0 && history_[i] < vocab_) seen_[history_[i]] = 0;
    }
    if (punctuation_) {
        if (!engine) throw std::invalid_argument("semantic punctuation requires an engine");
        punctuation_->penalize(*engine, penalized_.data());
    }
    if (greedy() || vocab_ == 1) return argmax(logits, vocab_);

    const int k = effective_top_k();
    const float temperature = config_.temperature;
    if (k < vocab_) {
        std::iota(idx_.begin(), idx_.end(), 0);
        std::nth_element(idx_.begin(), idx_.begin() + k, idx_.end(), [&](int a, int b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        std::fill(probs_.begin(), probs_.end(), 0.f);
    }
    const float mx = *std::max_element(logits, logits + vocab_);
    double sum = 0.0;
    for (int j = 0; j < k; ++j) {
        const int i = k < vocab_ ? idx_[j] : j;
        probs_[i] = std::exp((logits[i] - mx) / temperature);
        sum += probs_[i];
    }
    if (config_.min_p > 0.f) {
        // the most likely token has exp(0) = 1 before normalisation
        const float thr = config_.min_p;
        double kept = 0.0;
        for (int i = 0; i < vocab_; ++i) {
            if (probs_[i] < thr) probs_[i] = 0.f;
            kept += probs_[i];
        }
        sum = kept;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) throw std::runtime_error("invalid sampling probability sum");
    for (int i = 0; i < vocab_; ++i) probs_[i] = (float)(probs_[i] / sum);

    float r = next_float();
    if (config_.top_p <= 0.f || config_.top_p >= 1.f) {
        float cdf = 0.f;
        for (int i = 0; i < vocab_; ++i) {
            cdf += probs_[i];
            if (r < cdf) return i;
        }
        if (k < vocab_) {
            for (int i = vocab_ - 1; i >= 0; --i)
                if (probs_[i] > 0.f) return i;
        }
        return vocab_ - 1;
    }

    // nucleus: tokens below (1-p)/(n-1) can never be part of the nucleus, drop them before sorting
    const float cutoff = (1.f - config_.top_p) / (float)(vocab_ - 1);
    int n = 0;
    for (int i = 0; i < vocab_; ++i)
        if (probs_[i] >= cutoff) idx_[n++] = i;
    if (n == 0) return argmax(probs_.data(), vocab_);
    std::sort(idx_.begin(), idx_.begin() + n, [&](int a, int b) { return probs_[a] > probs_[b]; });
    float cum = 0.f;
    int last = n - 1;
    for (int i = 0; i < n; ++i) {
        cum += probs_[idx_[i]];
        if (cum > config_.top_p) {
            last = i;
            break;
        }
    }
    float target = r * cum, cdf = 0.f;
    for (int i = 0; i <= last; ++i) {
        cdf += probs_[idx_[i]];
        if (target < cdf) return idx_[i];
    }
    return idx_[last];
}

}  // namespace tinf
