#include "rule/completer.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>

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

bool isNumericField(const std::string &field) {
    if (field.empty()) return false;
    for (char character : field) {
        if (!std::isdigit(static_cast<unsigned char>(character)) && character != '.') return false;
    }
    return true;
}

/* One dictionary line: `word [freq [tag]]`; only the first two fields matter. */
bool parseLine(std::string_view line, std::string &word, double &frequency) {
    size_t start = 0;
    while (start < line.size() && isSpace(line[start])) start++;
    if (start >= line.size() || line[start] == '#') return false;

    size_t wordEnd = start;
    while (wordEnd < line.size() && !isSpace(line[wordEnd])) wordEnd++;
    word.assign(line.substr(start, wordEnd - start));

    frequency = 0.0;
    size_t fieldStart = wordEnd;
    while (fieldStart < line.size() && isSpace(line[fieldStart])) fieldStart++;
    if (fieldStart >= line.size()) return true;
    size_t fieldEnd = fieldStart;
    while (fieldEnd < line.size() && !isSpace(line[fieldEnd])) fieldEnd++;
    const std::string field(line.substr(fieldStart, fieldEnd - fieldStart));
    if (isNumericField(field)) frequency = std::strtod(field.c_str(), nullptr);
    return true;
}

}  // namespace

CompleterStatus TrieCompleter::build(std::string_view dictionary) {
    nodes_.clear();
    entries_.clear();
    maxFrequency_ = 0.0;
    nodes_.emplace_back();

    size_t lineStart = 0;
    while (lineStart < dictionary.size()) {
        size_t lineEnd = dictionary.find('\n', lineStart);
        if (lineEnd == std::string_view::npos) lineEnd = dictionary.size();
        const std::string line(dictionary.substr(lineStart, lineEnd - lineStart));
        lineStart = lineEnd + 1;

        std::string word;
        double frequency = 0.0;
        if (!parseLine(line, word, frequency)) continue;

        size_t offset = 0;
        uint32_t node = 0;
        while (offset < word.size()) {
            char32_t codePoint = 0;
            if (!decodeCodePoint(word, offset, codePoint)) return CompleterStatus::InvalidLine;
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
            entries_.push_back(CompletionEntry{word, frequency});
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
    hit.score = maxFrequency_ > 0.0 ? entry.frequency / maxFrequency_ : 0.0;
    return hit;
}

void TrieCompleter::collect(uint32_t node, std::vector<CompletionHit> &hits) const {
    const Node &current = nodes_[node];
    if (current.terminal != kNoEntry) hits.push_back(makeHit(current.terminal));
    for (const auto &child : current.next) collect(child.second, hits);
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
    std::sort(hits.begin(), hits.end(), [](const CompletionHit &left, const CompletionHit &right) {
        if (left.frequency != right.frequency) return left.frequency > right.frequency;
        return left.text < right.text;
    });
    if (hits.size() > limit) hits.resize(limit);
    return hits;
}

}  // namespace ortt
