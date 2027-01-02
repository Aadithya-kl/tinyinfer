#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace tinf {
class Engine;
struct SamplerConfig;

class SemanticPunctuation {
public:
    SemanticPunctuation(const SamplerConfig& config, int vocab);
    void classify_candidate(std::size_t id, std::string_view piece);
    void clear();
    void append(const float* hidden, int dim, std::string_view piece);
    void penalize(Engine& engine, float* scores);

private:
    struct SentenceSegment {
        explicit SentenceSegment(std::size_t dim) : hidden(dim) {}
        std::vector<float> hidden;
        std::size_t token_count = 0;
        double weight_sum = 0;
        bool has_text = false, closed = false;
    };
    struct PieceMarks { bool boundary = false, text = false; };
    PieceMarks scan_piece(std::string_view piece);
    void finalize_sentence(SentenceSegment& sentence);
    double difference();

    std::size_t min_segment_, stop_merging_at_, hard_limit_;
    float decrease_, threshold_, beta_;
    std::uint32_t utf8_code_ = 0, utf8_minimum_ = 0, utf8_remaining_ = 0;
    std::vector<SentenceSegment> sentences_;
    std::vector<double> background_sum_;
    std::vector<unsigned char> punctuation_mask_;
    std::vector<float> difference_, projection_;
};
}  // namespace tinf
