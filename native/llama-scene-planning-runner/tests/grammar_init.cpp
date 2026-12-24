#include "json-schema-to-grammar.h"
#include "llama.h"
#include "log.h"
#include "nlohmann/json.hpp"
#include "runner_runtime.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "expected synthetic vocabulary model and planning schema paths\n";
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

    int result = 1;
    try {
        common_params runtime_params;
        runtime_params.warmup = true;
        runtime_params.sampling.temp = 0.8f;
        media_generation::apply_scene_planning_runtime_profile(runtime_params);
        if (runtime_params.warmup
            || runtime_params.sampling.temp
                != 0.2f) {
            throw std::runtime_error("planning startup profile did not apply");
        }

        std::ifstream schema_file(argv[2], std::ios::binary);
        if (!schema_file) {
            throw std::runtime_error("schema fixture did not open");
        }
        const std::string schema_text{
            std::istreambuf_iterator<char>(schema_file),
            std::istreambuf_iterator<char>()
        };
        const auto schema = nlohmann::ordered_json::parse(schema_text);
        const std::string grammar = json_schema_to_grammar(schema);
        const llama_vocab *vocab = llama_model_get_vocab(model);
        const llama_token bos = llama_vocab_bos(vocab);
        if (llama_vocab_is_eog(vocab, bos) || !llama_vocab_is_control(vocab, bos)) {
            throw std::runtime_error("synthetic vocabulary lacks a non-EOG control BOS token");
        }
        if (common_token_to_piece(vocab, bos, true) != "<s>"
            || media_generation::render_generated_token_piece(vocab, bos) != "<s>") {
            throw std::runtime_error("runner output conversion drops a non-EOG control token");
        }
        if (!media_generation::exact_grammar_sampler_initializes(vocab, grammar)) {
            throw std::runtime_error("synthetic schema grammar did not initialize");
        }
        if (media_generation::exact_grammar_sampler_initializes(vocab, "root ::= (")) {
            throw std::runtime_error("invalid grammar passed the initialization check");
        }
        result = 0;
    } catch (const std::exception &error) {
        std::cerr << "synthetic grammar initialization failed: " << error.what() << '\n';
    }

    llama_model_free(model);
    return result;
}
