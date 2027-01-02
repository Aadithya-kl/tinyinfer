#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tinf {

// Only generated IDs from the current reply participate in suffix matching.
class ReserveZ {
public:
    void reset() {
        tokens_.clear();
        matches_.clear();
    }

    void append(int token, std::size_t minimum, std::size_t window = 0) {
        if (minimum == 0 || token < 0) throw std::invalid_argument("invalid ReserveZ token or threshold");
        if (window && tokens_.size() >= window)
            tokens_.erase(tokens_.begin(), tokens_.end() - (window - 1));
        tokens_.push_back(token);
        minimum_ = minimum;
        matches_.clear();
        const auto n = tokens_.size();
        if (n <= minimum) return;

        // Z on the reversed sequence, without materializing a reversed copy.
        z_.resize(n);
        std::size_t left = 0, right = 0;
        for (std::size_t offset = 1; offset <= n - minimum; ++offset) {
            std::size_t len = offset < right ? std::min(right - offset, z_[offset - left]) : 0;
            while (len < n - offset && tokens_[n - 1 - len] == tokens_[n - 1 - offset - len])
                ++len;
            z_[offset] = len;
            if (offset + len > right) {
                left = offset;
                right = offset + len;
            }
            if (len >= minimum) matches_.push_back({tokens_[n - offset], len - minimum});
        }
    }

    bool active() const { return !matches_.empty(); }

    void penalize(const float* raw, std::vector<float>& scores, double alpha, bool linear = false) const {
        for (const auto& match : matches_) {
            const int id = match.successor;
            auto& current = scores.at(id);
            // Always subtract from raw so repeated successors take the maximum penalty.
            // Double every two extra tokens. At 2^300 even the smallest positive
            // float alpha saturates a float logit, so longer runs need no larger exponent.
            const double exponent = std::min(300.0, match.extra_tokens / 2.0);
            const double scale = linear ? double(match.extra_tokens + minimum_) : std::exp2(exponent);
            const double score = raw[id] - alpha * scale;
            current = std::min(current, float(std::max(score, -double(std::numeric_limits<float>::max()))));
        }
    }

private:
    struct Match { int successor; std::size_t extra_tokens; };
    std::size_t minimum_ = 0;
    std::vector<int> tokens_;
    std::vector<std::size_t> z_;
    std::vector<Match> matches_;
};

}  // namespace tinf
