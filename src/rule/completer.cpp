#include "rule/completer.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace ortt {

namespace {

bool decodeCodePoint(std::string_view input, size_t &offset, char32_t &codePoint) {
    const size_t length = input.size();
    if (offset >= length) return false;
    const unsigned char lead = static_cast<unsigned char>(input[offset]);
    size_t extra = 0;
    char32_t value = 0;
    if (lead < 0x80) {
        codePoint = lead;
        offset += 1;
        return true;
    } else if ((lead & 0xE0) == 0xC0) {
        extra = 1;
        value = lead & 0x1F;
    } else if ((lead & 0xF0) == 0xE0) {
        extra = 2;
        value = lead & 0x0F;
    } else if ((lead & 0xF8) == 0xF0) {
        extra = 3;
        value = lead & 0x07;
    } else {
        return false;
    }
    if (offset + extra >= length) return false;
    for (size_t index = 1; index <= extra; index++) {
        const unsigned char continuation = static_cast<unsigned char>(input[offset + index]);
        if ((continuation & 0xC0) != 0x80) return false;
        value = (value << 6) | (continuation & 0x3F);
    }
    if ((extra == 1 && value < 0x80) || (extra == 2 && value < 0x800) ||
        (extra == 3 && value < 0x10000) || (value >= 0xD800 && value <= 0xDFFF) ||
        value > 0x10FFFF) {
        return false;
    }
    codePoint = value;
    offset += extra + 1;
    return true;
}

bool isSpace(char character) {
    return character == ' ' || character == '\t' || character == '\r';
}

/*
 * Frequency is a non-negative finite decimal: digits with at most one decimal
 * point.  Parsed by hand so the dictionary format is independent of the process
 * locale (a de_DE LC_NUMERIC could otherwise swap the decimal separator).
 * Scientific notation, a leading/trailing dot, a sign, NaN and Inf are
 * rejected; an overflowing magnitude cannot become Inf and divide into NaN.
 */
bool parseFrequency(const std::string &field, double &out) {
    if (field.empty()) return false;
    int dots = 0;
    for (char character : field) {
        if (character == '.') {
            ++dots;
            if (dots > 1) return false;
        } else if (character < '0' || character > '9') {
            return false;
        }
    }
    if (field.front() == '.' || field.back() == '.') return false;

    double value = 0.0;
    size_t i = 0;
    while (i < field.size() && field[i] != '.') {
        value = value * 10.0 + (field[i] - '0');
        ++i;
    }
    if (i < field.size() && field[i] == '.') {
        ++i;
        double scale = 10.0;
        while (i < field.size()) {
            value += (field[i] - '0') / scale;
            scale *= 10.0;
            ++i;
        }
    }
    if (!std::isfinite(value) || value < 0.0) return false;
    out = value;
    return true;
}

enum class LineParse { Skip, Ok, Invalid };

/* One dictionary line: `word [freq [tag]]`; only the first two fields matter. */
LineParse parseLine(std::string_view line, std::string &word, double &frequency) {
    size_t start = 0;
    while (start < line.size() && isSpace(line[start])) start++;
    if (start >= line.size() || line[start] == '#') return LineParse::Skip;

    size_t wordEnd = start;
    while (wordEnd < line.size() && !isSpace(line[wordEnd])) wordEnd++;
    word.assign(line.substr(start, wordEnd - start));

    frequency = 0.0;
    size_t fieldStart = wordEnd;
    while (fieldStart < line.size() && isSpace(line[fieldStart])) fieldStart++;
    if (fieldStart >= line.size()) return LineParse::Ok;
    size_t fieldEnd = fieldStart;
    while (fieldEnd < line.size() && !isSpace(line[fieldEnd])) fieldEnd++;
    const std::string field(line.substr(fieldStart, fieldEnd - fieldStart));
    if (!parseFrequency(field, frequency)) return LineParse::Invalid;
    return LineParse::Ok;
}

}  // namespace

CompleterStatus TrieCompleter::build(std::string_view dictionary) {
    nodes_.clear();
    entries_.clear();
    maxFrequency_ = 0.0;
    nodes_.emplace_back();

    if (dictionary.size() > kMaxDictionaryBytes) return CompleterStatus::InvalidLine;

    size_t lineStart = 0;
    while (lineStart < dictionary.size()) {
        size_t lineEnd = dictionary.find('\n', lineStart);
        if (lineEnd == std::string_view::npos) lineEnd = dictionary.size();
        const std::string line(dictionary.substr(lineStart, lineEnd - lineStart));
        lineStart = lineEnd + 1;

        std::string word;
        double frequency = 0.0;
        const LineParse parsed = parseLine(line, word, frequency);
        if (parsed == LineParse::Skip) continue;
        if (parsed == LineParse::Invalid) return CompleterStatus::InvalidLine;

        size_t offset = 0;
        uint32_t node = 0;
        size_t wordCodePoints = 0;
        while (offset < word.size()) {
            char32_t codePoint = 0;
            if (!decodeCodePoint(word, offset, codePoint)) return CompleterStatus::InvalidLine;
            if (++wordCodePoints > kMaxWordCodePoints) return CompleterStatus::InvalidLine;
            const auto &next = nodes_[node].next;
            const auto found = next.find(codePoint);
            if (found == next.end()) {
                nodes_.emplace_back();
                const uint32_t created = static_cast<uint32_t>(nodes_.size() - 1);
                nodes_[node].next.emplace(codePoint, created);
                node = created;
            } else {
                node = found->second;
            }
        }

        if (nodes_[node].terminal != kNoEntry) {
            entries_[nodes_[node].terminal].frequency =
                std::max(entries_[nodes_[node].terminal].frequency, frequency);
        } else {
            if (entries_.size() >= kMaxEntries) return CompleterStatus::InvalidLine;
            CompletionEntry entry;
            entry.text = word;
            entry.frequency = frequency;
            entry.ordinal = entries_.size();
            entries_.push_back(std::move(entry));
            nodes_[node].terminal = entries_.size() - 1;
        }
        maxFrequency_ = std::max(maxFrequency_, frequency);
    }

    if (entries_.empty()) return CompleterStatus::EmptyDictionary;
    return CompleterStatus::Ok;
}

CompletionHit TrieCompleter::makeHit(size_t entryIndex) const {
    const CompletionEntry &entry = entries_[entryIndex];
    CompletionHit hit;
    hit.text = entry.text;
    hit.frequency = entry.frequency;
    hit.ordinal = entry.ordinal;
    hit.score = maxFrequency_ > 0.0 ? entry.frequency / maxFrequency_ : 0.0;
    return hit;
}

void TrieCompleter::collect(uint32_t root, std::vector<CompletionHit> &hits) const {
    // Explicit stack instead of recursion: trie depth follows the longest word,
    // and an external dictionary must not drive call-stack growth.
    std::vector<uint32_t> stack;
    stack.push_back(root);
    while (!stack.empty()) {
        const uint32_t node = stack.back();
        stack.pop_back();
        const Node &current = nodes_[node];
        if (current.terminal != kNoEntry) hits.push_back(makeHit(current.terminal));
        for (const auto &child : current.next) stack.push_back(child.second);
    }
}

std::vector<CompletionHit> TrieCompleter::complete(std::string_view prefix, size_t limit) const {
    if (limit == 0 || entries_.empty()) return {};

    uint32_t node = 0;
    size_t offset = 0;
    while (offset < prefix.size()) {
        char32_t codePoint = 0;
        if (!decodeCodePoint(prefix, offset, codePoint)) return {};
        const auto &next = nodes_[node].next;
        const auto found = next.find(codePoint);
        if (found == next.end()) return {};
        node = found->second;
    }

    std::vector<CompletionHit> hits;
    collect(node, hits);
    // Frequency descending; ties break by source-dictionary position so the
    // order is stable and does not follow container traversal.
    std::sort(hits.begin(), hits.end(), [](const CompletionHit &left, const CompletionHit &right) {
        if (left.frequency != right.frequency) return left.frequency > right.frequency;
        return left.ordinal < right.ordinal;
    });
    if (hits.size() > limit) hits.resize(limit);
    return hits;
}

}  // namespace ortt
