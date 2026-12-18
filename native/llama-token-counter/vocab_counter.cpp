#include "chat.h"
#include "llama.h"
#include "log.h"

#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr char kMtmdMediaMarker[] = "<__media__>";

void discard_log(enum ggml_log_level, const char *, void *) {}

class backend_session {
public:
    backend_session() { llama_backend_init(); }
    ~backend_session() { llama_backend_free(); }

    backend_session(const backend_session &) = delete;
    backend_session &operator=(const backend_session &) = delete;
};

std::vector<llama_token> tokenize_mtmd_text(const llama_vocab *vocab,
                                            const std::string &text) {
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("formatted prompt is too large");
    }

    const auto text_length = static_cast<int32_t>(text.size());
    std::vector<llama_token> tokens(text.size());
    int32_t count = 0;

    if (text_length > 0) {
        count = llama_tokenize(vocab, text.data(), text_length, tokens.data(),
                               text_length, false, true);
        if (count == std::numeric_limits<int32_t>::min()) {
            throw std::runtime_error("tokenization size overflow");
        }
        if (count < 0) {
            const int32_t required = -count;
            tokens.resize(static_cast<std::size_t>(required));
            count = llama_tokenize(vocab, text.data(), text_length, tokens.data(),
                                   required, false, true);
            if (count != required) {
                throw std::runtime_error("tokenization retry failed");
            }
        } else {
            tokens.resize(static_cast<std::size_t>(count));
        }
    }

    // MTMD tokenizes text without specials, then adds first-turn BOS and EOS.
    if (llama_vocab_get_add_bos(vocab)) {
        tokens.insert(tokens.begin(), llama_vocab_bos(vocab));
    }
    if (llama_vocab_get_add_eos(vocab)) {
        tokens.push_back(llama_vocab_eos(vocab));
    }
    return tokens;
}

int fail(const char *message) {
    std::cerr << "error: " << message << '\n';
    return 1;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) {
        return fail("usage: media-generation-llama-vocab-counter MODEL.gguf < rendered-prompt.txt");
    }

    ggml_log_set(discard_log, nullptr);
    llama_log_set(discard_log, nullptr);
    common_log_set_verbosity_thold(-1);
    backend_session backend;

    try {
        const std::string input{std::istreambuf_iterator<char>(std::cin),
                                 std::istreambuf_iterator<char>()};
        if (std::cin.bad()) {
            return fail("could not read prompt from stdin");
        }

        auto model_params = llama_model_default_params();
        model_params.vocab_only = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], model_params), &llama_model_free);
        if (!model) {
            return fail("could not load model vocabulary");
        }
        if (llama_model_chat_template(model.get(), nullptr) == nullptr) {
            return fail("model has no default chat template");
        }

        auto templates = common_chat_templates_init(model.get(), "");
        if (!templates) {
            return fail("could not load chat template");
        }

        const std::vector<common_chat_msg> history;
        const auto *vocab = llama_model_get_vocab(model.get());
        if (vocab == nullptr) {
            return fail("model has no vocabulary");
        }

        std::size_t start = 0;
        while (true) {
            const std::size_t separator = input.find('\0', start);
            const std::string prompt = input.substr(
                start,
                separator == std::string::npos ? std::string::npos : separator - start);
            common_chat_msg message;
            message.role = "user";
            message.content = prompt;
            const std::string formatted = common_chat_format_single(
                templates.get(), history, message, true, false);
            if (formatted.find(kMtmdMediaMarker) != std::string::npos) {
                return fail("the MTMD media marker requires an image");
            }
            const auto tokens = tokenize_mtmd_text(vocab, formatted);
            std::cout << tokens.size() << '\n';
            if (!std::cout) {
                return fail("could not write token count");
            }
            if (separator == std::string::npos) {
                break;
            }
            start = separator + 1;
        }
        return std::cout ? 0 : 1;
    } catch (...) {
        return fail("token counting failed");
    }
}
