#pragma once

#include <algorithm>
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

    void append(int token, std::size_t minimum) {
        if (minimum == 0 || token < 0) throw std::invalid_argument("invalid ReserveZ token or threshold");
        tokens_.push_back(token);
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
            if (len >= minimum) matches_.push_back({tokens_[n - offset], len});
        }
    }

    bool active() const { return !matches_.empty(); }

    void penalize(const float* raw, std::vector<float>& scores, double alpha) const {
        for (const auto& match : matches_) {
            const int id = match.successor;
            auto& current = scores.at(id);
            // Always subtract from raw so repeated successors take the maximum penalty.
            const double score = raw[id] - alpha * match.length;
            current = std::min(current, float(std::max(score, -double(std::numeric_limits<float>::max()))));
        }
    }

private:
    struct Match { int successor; std::size_t length; };
    std::vector<int> tokens_;
    std::vector<std::size_t> z_;
    std::vector<Match> matches_;
};

}  // namespace tinf
