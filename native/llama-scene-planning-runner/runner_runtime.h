#pragma once

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace media_generation {

inline constexpr float kScenePlanningSamplingTemperature = 0.2f;

inline void apply_scene_planning_runtime_profile(common_params & params) {
    params.warmup = false;
    params.sampling.temp = kScenePlanningSamplingTemperature;
}

struct PromptDecodeBatch {
    std::size_t token_offset;
    std::size_t token_count;
    bool final_batch;
};

inline std::vector<PromptDecodeBatch> plan_prompt_decode_batches(
    std::size_t token_count,
    std::size_t maximum_batch_size
) {
    std::vector<PromptDecodeBatch> batches;
    if (token_count == 0 || maximum_batch_size == 0) {
        return batches;
    }

    for (std::size_t token_offset = 0; token_offset < token_count;) {
        const std::size_t batch_count =
            std::min(maximum_batch_size, token_count - token_offset);
        token_offset += batch_count;
        batches.push_back(
            {token_offset - batch_count, batch_count, token_offset == token_count}
        );
    }
    return batches;
}

inline bool exact_grammar_sampler_initializes(
    const llama_vocab *vocab,
    std::string_view grammar
) {
    if (vocab == nullptr || grammar.empty() || grammar.find('\0') != std::string_view::npos) {
        return false;
    }

    const std::string grammar_text(grammar);
    llama_sampler *sampler = llama_sampler_init_grammar(
        vocab,
        grammar_text.c_str(),
        "root"
    );
    if (sampler == nullptr) {
        return false;
    }
    llama_sampler_free(sampler);
    return true;
}

inline std::string render_generated_token_piece(
    const llama_vocab *vocab,
    llama_token token
) {
    return common_token_to_piece(vocab, token, true);
}

}  // namespace media_generation
