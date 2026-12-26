#include "arg.h"
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "runner_protocol.h"
#include "runner_runtime.h"
#include "sampling.h"

#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kRequiredContextTokens = 4096;
constexpr int kRequiredOutputTokens = 512;

void diagnostics_to_stderr(enum ggml_log_level, const char *text, void *) {
    if (text != nullptr) {
        media_generation::write_diagnostic(std::cerr, text);
    }
}

void print_usage(int, char **) {
    std::fputs("usage: media-generation-llama-scene-planner --model FILE --ctx-size 4096 --offline --file FILE --json-schema-file FILE --predict 512 --single-turn --no-escape [Metal options]\n", stderr);
}

int fail(const char *message) {
    std::fprintf(stderr, "scene planning runner: %s\n", message);
    return 1;
}

bool has_remote_model_reference(const common_params_model &model) {
    return !model.url.empty() || !model.hf_repo.empty() || !model.hf_file.empty()
        || !model.docker_repo.empty();
}

std::string render_single_turn_prompt(
    const common_chat_templates *templates,
    const common_params &params
) {
    common_chat_msg user;
    user.role = "user";
    user.content = params.prompt;

    const std::vector<common_chat_msg> history;
    const std::string counter_format = common_chat_format_single(
        templates,
        history,
        user,
        true,
        params.use_jinja
    );

    common_chat_templates_inputs inputs;
    inputs.use_jinja = params.use_jinja;
    inputs.messages = {user};
    inputs.add_generation_prompt = true;
    inputs.force_pure_content = params.force_pure_content_parser;
    const std::string completion_format = common_chat_templates_apply(templates, inputs).prompt;
    if (counter_format != completion_format) {
        throw std::runtime_error("prompt formatting paths disagree");
    }
    return counter_format;
}

int run(int argc, char **argv) {
    common_init();
    llama_log_set(diagnostics_to_stderr, nullptr);
    ggml_log_set(diagnostics_to_stderr, nullptr);
    common_log_set_verbosity_thold(-1);

    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMPLETION, print_usage)) {
        return 2;
    }
    common_log_set_verbosity_thold(-1);

    if (!params.offline || !params.single_turn || params.prompt.empty()
        || params.use_jinja || params.escape) {
        return fail("offline single-turn input is required");
    }
    if (params.n_ctx != kRequiredContextTokens || params.n_predict != kRequiredOutputTokens) {
        return fail("planning context or output bound does not match the qualified contract");
    }
    if (params.sampling.grammar.type != COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT
        || params.sampling.grammar.empty()) {
        return fail("the exact JSON schema output format is required");
    }
    if (params.model.path.empty() || has_remote_model_reference(params.model)
        || !params.mmproj.path.empty() || has_remote_model_reference(params.mmproj)
        || !params.image.empty() || params.speculative.type != COMMON_SPECULATIVE_TYPE_NONE
        || !params.speculative.draft.mparams.path.empty()
        || has_remote_model_reference(params.speculative.draft.mparams)) {
        return fail("remote or multimodal inputs are not supported by the text runner");
    }

    try {
        media_generation::apply_scene_planning_runtime_profile(params);
        auto initialized = common_init_from_params(params);
        llama_context *context = initialized->context();
        llama_model *model = initialized->model();
        if (context == nullptr || model == nullptr) {
            return fail("model or context could not be initialized");
        }
        const llama_vocab *vocab = llama_model_get_vocab(model);
        if (!media_generation::exact_grammar_sampler_initializes(
                vocab,
                common_grammar_value(params.sampling.grammar)
            )) {
            return fail("the exact JSON schema grammar could not initialize");
        }
        common_sampler *sampler = initialized->sampler(0);
        if (sampler == nullptr) {
            return fail("schema sampler wrapper could not be initialized");
        }
        if (llama_n_ctx(context) != kRequiredContextTokens) {
            return fail("runtime context does not match the qualified token bound");
        }

        auto templates = common_chat_templates_init(model, params.chat_template);
        if (!common_chat_templates_was_explicit(templates.get())) {
            return fail("the pinned model chat template is unavailable");
        }

        const std::string formatted_prompt = render_single_turn_prompt(templates.get(), params);
        const std::vector<llama_token> prompt_tokens = common_tokenize(
            context,
            formatted_prompt,
            true,
            true
        );
        if (prompt_tokens.empty()
            || prompt_tokens.size() + static_cast<std::size_t>(kRequiredOutputTokens)
                > static_cast<std::size_t>(llama_n_ctx(context))) {
            return fail("rendered prompt exceeds the qualified context budget");
        }

        const auto prompt_batches = media_generation::plan_prompt_decode_batches(
            prompt_tokens.size(),
            static_cast<std::size_t>(llama_n_batch(context))
        );
        if (prompt_batches.empty()) {
            return fail("prompt decode batch limit is unavailable");
        }

        int past_tokens = 0;
        const std::vector<llama_seq_id> sequence_ids{0};
        for (const auto & planned_batch : prompt_batches) {
            llama_batch batch = llama_batch_init(
                static_cast<int32_t>(planned_batch.token_count),
                0,
                1
            );
            if (batch.token == nullptr) {
                llama_batch_free(batch);
                return fail("prompt decode batch allocation failed");
            }
            for (std::size_t index = 0; index < planned_batch.token_count; ++index) {
                const bool output_logits = planned_batch.final_batch
                    && index + 1 == planned_batch.token_count;
                common_batch_add(
                    batch,
                    prompt_tokens[planned_batch.token_offset + index],
                    past_tokens + static_cast<int>(index),
                    sequence_ids,
                    output_logits
                );
            }
            const int decode_result = llama_decode(context, batch);
            llama_batch_free(batch);
            if (decode_result != 0) {
                return fail("prompt evaluation failed");
            }
            past_tokens += static_cast<int>(planned_batch.token_count);
        }

        std::string response;
        response.reserve(4096);
        for (int generated = 0; generated < kRequiredOutputTokens; ++generated) {
            const llama_token token = common_sampler_sample(sampler, context, -1);
            if (token == LLAMA_TOKEN_NULL) {
                return fail("sampling failed");
            }
            common_sampler_accept(sampler, token, true);
            if (llama_vocab_is_eog(vocab, token)) {
                break;
            }

            const std::string piece = media_generation::render_generated_token_piece(vocab, token);
            if (!media_generation::append_response_piece(response, piece)) {
                return fail("response exceeded the output byte limit");
            }

            llama_batch batch = llama_batch_init(1, 0, 1);
            common_batch_add(batch, token, past_tokens, {0}, true);
            const int decode_result = llama_decode(context, batch);
            llama_batch_free(batch);
            if (decode_result != 0) {
                return fail("response evaluation failed");
            }
            ++past_tokens;
        }

        if (!media_generation::write_single_json_document(std::cout, response)) {
            return fail("could not write the bounded response document");
        }
        return 0;
    } catch (const std::exception &) {
        return fail("local initialization or generation failed");
    }
}

}  // namespace

int main(int argc, char **argv) {
    return run(argc, argv);
}
