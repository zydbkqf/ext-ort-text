#include "rewrite/rewrite_profile.h"

#include "text_error.h"

namespace ortt {

namespace {

bool isWhitespaceOnly(std::string_view text) {
    for (char c : text) {
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') return false;
    }
    return true;
}

void encodeOrThrow(const TokenizerAdapter &tokenizer, std::string_view text, TokenizedSequence &out) {
    const TokenizerError error = tokenizer.encode(text, /*addSpecialTokens=*/false, out);
    switch (error) {
        case TokenizerError::None: return;
        case TokenizerError::InputTooLong:
            throw TextError(TextErrorCode::InputTooLong, "the tokenizer refused the sentence");
        case TokenizerError::InvalidUtf8Input:
            throw TextError(TextErrorCode::InvalidUnicodeInput, "the sentence is not valid UTF-8");
        case TokenizerError::AbiMismatch:
            // The archive was built against a different header: a packaging fault,
            // and it must not be reported as a bad sentence.
            throw TextError(TextErrorCode::TokenizerAbiMismatch,
                            "the tokenizer library was built against a different ABI");
        default:
            throw TextError(TextErrorCode::InvalidInput,
                            std::string("the tokenizer could not encode the sentence: ") + toString(error));
    }
}

}  // namespace

RewriteResult rewriteSentence(Seq2SeqEngine &engine, const TokenizerAdapter &tokenizer,
                              const RewriteConfig &config, std::string_view text) {
    if (text.empty() || isWhitespaceOnly(text)) {
        throw TextError(TextErrorCode::EmptyText, "the sentence to rewrite is empty");
    }

    std::string prompt;
    prompt.reserve(config.promptPrefix.size() + text.size());
    prompt.append(config.promptPrefix);
    prompt.append(text.data(), text.size());

    TokenizedSequence encoded;
    encodeOrThrow(tokenizer, prompt, encoded);

    Seq2SeqRequest request;
    request.sourceIds = encoded.ids;
    if (config.appendSourceEos) {
        // The id comes from the same catalog entry the engine reads, not from the
        // tokenizer: one id can be a separator here and a start token elsewhere.
        request.sourceIds.push_back(config.sourceEosId);
    }

    const Seq2SeqResult decoded = engine.run(request);

    RewriteResult result;
    if (decoded.finish == Seq2SeqFinish::MaxNewTokens) {
        // Half a sentence decoded is not "a shorter correction", it is an unknown
        // one.  Return the input and say so.
        result.text.assign(text.data(), text.size());
        result.truncated = true;
        return result;
    }

    std::string rewritten;
    if (tokenizer.decode(decoded.ids, /*skipSpecialTokens=*/true, rewritten) != TokenizerError::None) {
        result.text.assign(text.data(), text.size());
        result.decodeFailed = true;
        return result;
    }
    GuardedSentence guarded = guardRewriteOutput(text, std::move(rewritten));
    result.text = std::move(guarded.text);
    result.guard = guarded.guard;
    return result;
}

}  // namespace ortt
