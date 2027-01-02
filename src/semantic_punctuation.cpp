#include "tinf/semantic_punctuation.h"
#include "tinf/engine.h"
#include "tinf/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tinf {

SemanticPunctuation::SemanticPunctuation(const SamplerConfig& c, int vocab)
    : min_segment_(c.semantic_sentence_min),
      stop_merging_at_(c.semantic_max_tokens - c.semantic_tolerance),
      hard_limit_(size_t(c.semantic_max_tokens) + c.semantic_tolerance),
      decrease_(c.semantic_decrease), threshold_(c.semantic_threshold), beta_(c.semantic_penalty_beta),
      punctuation_mask_(vocab), projection_(vocab) {}

void SemanticPunctuation::clear() {
    sentences_.clear();
    background_sum_.clear();
    utf8_code_ = utf8_minimum_ = utf8_remaining_ = 0;
}

// Return the gate and write the matched sentence minus the mean of all completed sentences.
double SemanticPunctuation::difference() {
    if (sentences_.size() < 3 || beta_ == 0) return 0;
    const auto& current = sentences_.back();
    if (!current.has_text || current.token_count < std::max(size_t(1), min_segment_ / 2)) return 0;
    double square = 0;
    for (double x : current.hidden) square += x * x;
    if (square == 0) return 0;
    const size_t count = sentences_.size() - 1;
    double best = threshold_;
    size_t match = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& previous = sentences_[i].hidden;
        double dot = 0, norm = 0;
        for (size_t k = 0; k < previous.size(); ++k) {
            dot += double(current.hidden[k]) * previous[k];
            norm += double(previous[k]) * previous[k];
        }
        if (norm == 0) continue;
        const double similarity = dot / (std::sqrt(square) * std::sqrt(norm));
        if (similarity > best) {
            best = similarity;
            match = i;
        }
    }
    if (best <= threshold_) return 0;
    difference_.resize(current.hidden.size());
    for (size_t k = 0; k < difference_.size(); ++k)
        difference_[k] = float(sentences_[match].hidden[k] - background_sum_[k] / count);
    return (std::min(1.0, best) - threshold_) / (1.0 - threshold_);
}

void SemanticPunctuation::penalize(Engine& engine, float* scores) {
    const double gate = difference();
    if (gate == 0) return;
    if (size_t(engine.config().dim) != difference_.size() ||
        size_t(engine.config().vocab_size) != projection_.size())
        throw std::invalid_argument("semantic projection shape mismatch");
    engine.project_hidden(difference_.data(), projection_.data());
    for (size_t i = 0; i < projection_.size(); ++i) {
        if (punctuation_mask_[i] || projection_[i] <= 0) continue;
        if (!std::isfinite(projection_[i])) throw std::runtime_error("invalid semantic projection");
        const double adjusted = scores[i] - beta_ * gate * projection_[i];
        scores[i] = float(std::max(adjusted, -double(std::numeric_limits<float>::max())));
    }
}

SemanticPunctuation::PieceMarks SemanticPunctuation::scan_piece(std::string_view piece)
{
    PieceMarks marks;
    const auto classify = [&](std::uint32_t code) {
        switch (code) {
        case ',': case '.': case '!': case '?': case ';': case ':': case '\n': case '\r':
        case 0x3001: case 0x3002: case 0x2026: case 0x2028: case 0x2029:
        case 0xff0c: case 0xff0e: case 0xff01: case 0xff1f: case 0xff1b: case 0xff1a:
            marks.boundary = true; break;
        case ' ': case '\t': case '\v': case '\f': case '"': case '\'':
        case '(': case ')': case '[': case ']': case '{': case '}': case '<': case '>':
        case 0x3000: case 0x2018: case 0x2019: case 0x201c: case 0x201d:
        case 0x300c: case 0x300d: case 0x300e: case 0x300f: case 0xff08: case 0xff09:
            break;
        default: marks.text = true;
        }
    };
    // A UTF-8 character may span multiple tokens.
    for (unsigned char byte : piece) {
        if (utf8_remaining_) {
            if ((byte & 0xc0) == 0x80) {
                utf8_code_ = (utf8_code_ << 6) | (byte & 0x3f);
                if (--utf8_remaining_ == 0) {
                    const bool valid = utf8_code_ >= utf8_minimum_ && utf8_code_ <= 0x10ffff &&
                                       !(utf8_code_ >= 0xd800 && utf8_code_ <= 0xdfff);
                    classify(valid ? utf8_code_ : 0xfffd);
                }
                continue;
            }
            utf8_remaining_ = 0;
            classify(0xfffd);
        }
        if (byte < 0x80) classify(byte);
        else if (byte >= 0xc2 && byte <= 0xdf) {
            utf8_code_ = byte & 0x1f; utf8_remaining_ = 1; utf8_minimum_ = 0x80;
        } else if (byte >= 0xe0 && byte <= 0xef) {
            utf8_code_ = byte & 0x0f; utf8_remaining_ = 2; utf8_minimum_ = 0x800;
        } else if (byte >= 0xf0 && byte <= 0xf4) {
            utf8_code_ = byte & 0x07; utf8_remaining_ = 3; utf8_minimum_ = 0x10000;
        } else classify(0xfffd);
    }
    return marks;
}


void SemanticPunctuation::classify_candidate(std::size_t id, std::string_view piece)
{
    // A word ending in punctuation is still a word.
    constexpr std::u32string_view marks = U"，。！？；：、…．“”‘’「」『』（）【】《》〈〉—–·～";
    bool found = false;
    while (!piece.empty()) {
        const auto first = static_cast<unsigned char>(piece.front());
        piece.remove_prefix(1);
        if (first == ' ' || first == '\t') continue;
        if (first < 128) {
            if (first != '\n' && first != '\r' && !(first >= '!' && first <= '/') &&
                !(first >= ':' && first <= '@') && !(first >= '[' && first <= '`') &&
                !(first >= '{' && first <= '~')) return;
        } else {
            if (first < 0xe0 || first >= 0xf0 || piece.size() < 2) return;
            const auto second = static_cast<unsigned char>(piece[0]);
            const auto third = static_cast<unsigned char>(piece[1]);
            if ((second & 0xc0) != 0x80 || (third & 0xc0) != 0x80) return;
            const char32_t code = ((first & 15) << 12) | ((second & 63) << 6) | (third & 63);
            piece.remove_prefix(2);
            if (code == 0x3000) continue;
            if (code != 0x2028 && code != 0x2029 && marks.find(code) == marks.npos) return;
        }
        found = true;
    }
    punctuation_mask_.at(id) = found;
}

void SemanticPunctuation::finalize_sentence(SentenceSegment& sentence)
{
    const double inv_weight = 1.0 / sentence.weight_sum;
    for (std::size_t k = 0; k < background_sum_.size(); ++k) {
        auto& value = sentence.hidden.at(k);
        value = static_cast<float>(value * inv_weight);
        background_sum_.at(k) += value;
    }
}

void SemanticPunctuation::append(const float* hidden, int dim, std::string_view piece) {
    if (!hidden || dim <= 0 || (!background_sum_.empty() && background_sum_.size() != size_t(dim)))
        throw std::invalid_argument("invalid semantic hidden dimension");
    if (background_sum_.empty()) background_sum_.resize(dim);
    for (int k = 0; k < dim; ++k)
        if (!std::isfinite(hidden[k])) throw std::invalid_argument("invalid semantic hidden state");
    const auto marks = scan_piece(piece);
    if (sentences_.empty() || sentences_.back().closed)
        sentences_.emplace_back(background_sum_.size());
    auto& current = sentences_.back();
    // A closed segment can still absorb trailing punctuation.
    const bool full = current.token_count + 1 == hard_limit_;
    if (!current.has_text && (marks.text || full) && sentences_.size() > 1)
        finalize_sentence(sentences_[sentences_.size() - 2]);
    for (std::size_t k = 0; k < background_sum_.size(); ++k)
        current.hidden.at(k) = decrease_ * current.hidden.at(k) + hidden[k];
    ++current.token_count;
    current.weight_sum = decrease_ * current.weight_sum + 1.0;
    current.has_text = current.has_text || marks.text;
    current.closed = full || (current.token_count >= min_segment_ && marks.boundary && current.has_text);

    // Merge trailing punctuation and whitespace into the previous sentence.
    if (!full && !current.has_text && !utf8_remaining_ && sentences_.size() > 1) {
        auto& previous = sentences_[sentences_.size() - 2];
        if (previous.token_count >= stop_merging_at_ ||
            current.token_count > hard_limit_ - previous.token_count) return;
        const double decay = std::pow(static_cast<double>(decrease_), current.token_count);
        for (std::size_t k = 0; k < background_sum_.size(); ++k)
            previous.hidden.at(k) = static_cast<float>(decay * previous.hidden.at(k) + current.hidden.at(k));
        previous.weight_sum = decay * previous.weight_sum + current.weight_sum;
        previous.token_count += current.token_count;
        sentences_.pop_back();
    }
}

}  // namespace tinf
