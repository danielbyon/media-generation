#include "chat.h"
#include "llama.h"
#include "log.h"
#include "runner_runtime.h"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<llama_token> counter_tokenize(const llama_vocab *vocab, const std::string &text) {
    std::vector<llama_token> tokens(text.size());
    int32_t count = 0;
    if (!text.empty()) {
        count = llama_tokenize(
            vocab,
            text.data(),
            static_cast<int32_t>(text.size()),
            tokens.data(),
            static_cast<int32_t>(tokens.size()),
            false,
            true
        );
        if (count == std::numeric_limits<int32_t>::min()) {
            throw std::runtime_error("synthetic token count overflow");
        }
        if (count < 0) {
            const int32_t required = -count;
            tokens.resize(static_cast<std::size_t>(required));
            count = llama_tokenize(
                vocab,
                text.data(),
                static_cast<int32_t>(text.size()),
                tokens.data(),
                required,
                false,
                true
            );
            if (count != required) {
                throw std::runtime_error("synthetic token counter retry failed");
            }
        } else {
            tokens.resize(static_cast<std::size_t>(count));
        }
    }
    if (llama_vocab_get_add_bos(vocab)) {
        tokens.insert(tokens.begin(), llama_vocab_bos(vocab));
    }
    if (llama_vocab_get_add_eos(vocab)) {
        tokens.push_back(llama_vocab_eos(vocab));
    }
    return tokens;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "expected one synthetic vocabulary model path\n";
        return 2;
    }

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.vocab_only = true;
    llama_model *model = llama_model_load_from_file(argv[1], model_params);
    if (model == nullptr) {
        std::cerr << "synthetic vocabulary fixture did not load\n";
        return 1;
    }

    try {
        auto templates = common_chat_templates_init(model, "");
        const std::vector<std::string> prompts = {
            "A plain synthetic prompt.",
            " Keep leading and trailing spaces. ",
            "Literal escapes: \\n \\t \\\" and Unicode: café 雪.",
            "Escaped token spelling: \\<|im_start|> and visible token text: <|im_start|>.",
        };
        for (const std::string &prompt : prompts) {
            common_chat_msg user;
            user.role = "user";
            user.content = prompt;
            const std::vector<common_chat_msg> history;
            const std::string counter_format = common_chat_format_single(
                templates.get(), history, user, true, false
            );
            common_chat_templates_inputs inputs;
            inputs.use_jinja = false;
            inputs.messages = {user};
            inputs.add_generation_prompt = true;
            const std::string completion_format = common_chat_templates_apply(
                templates.get(), inputs
            ).prompt;
            if (counter_format != completion_format
                || counter_format.find(prompt) == std::string::npos) {
                throw std::runtime_error("synthetic rendered prompt changed or diverged");
            }
            std::vector<llama_token> runner_tokens(completion_format.size() + 1);
            const int32_t runner_count = llama_tokenize(
                llama_model_get_vocab(model),
                completion_format.data(),
                static_cast<int32_t>(completion_format.size()),
                runner_tokens.data(),
                static_cast<int32_t>(runner_tokens.size()),
                true,
                true
            );
            if (runner_count < 0) {
                throw std::runtime_error("synthetic runner tokenization exceeded its bound");
            }
            runner_tokens.resize(static_cast<std::size_t>(runner_count));
            const auto counter_tokens = counter_tokenize(
                llama_model_get_vocab(model), counter_format
            );
            if (runner_tokens != counter_tokens) {
                throw std::runtime_error("synthetic runner and counter tokens differ");
            }
        }

        const auto at_batch_limit = media_generation::plan_prompt_decode_batches(
            2048,
            2048
        );
        if (at_batch_limit.size() != 1
            || at_batch_limit[0].token_offset != 0
            || at_batch_limit[0].token_count != 2048
            || !at_batch_limit[0].final_batch) {
            throw std::runtime_error("prompt at the native batch limit was split incorrectly");
        }

        const auto above_batch_limit = media_generation::plan_prompt_decode_batches(
            2049,
            2048
        );
        if (above_batch_limit.size() != 2
            || above_batch_limit[0].token_offset != 0
            || above_batch_limit[0].token_count != 2048
            || above_batch_limit[0].final_batch
            || above_batch_limit[1].token_offset != 2048
            || above_batch_limit[1].token_count != 1
            || !above_batch_limit[1].final_batch) {
            throw std::runtime_error("prompt above the native batch limit was split incorrectly");
        }

        const auto at_app_limit = media_generation::plan_prompt_decode_batches(
            3584,
            2048
        );
        if (at_app_limit.size() != 2
            || at_app_limit[0].token_offset != 0
            || at_app_limit[0].token_count != 2048
            || at_app_limit[0].final_batch
            || at_app_limit[1].token_offset != 2048
            || at_app_limit[1].token_count != 1536
            || !at_app_limit[1].final_batch) {
            throw std::runtime_error("maximum admitted prompt was split incorrectly");
        }
        if (!media_generation::plan_prompt_decode_batches(0, 2048).empty()
            || !media_generation::plan_prompt_decode_batches(2048, 0).empty()) {
            throw std::runtime_error("empty prompt batch plans were accepted");
        }
    } catch (const std::exception &error) {
        std::cerr << "synthetic prompt parity failed: " << error.what() << '\n';
        llama_model_free(model);
        return 1;
    }

    llama_model_free(model);
    return 0;
}
