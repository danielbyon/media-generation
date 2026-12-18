# Vocabulary-only prompt counter

The counter reads fully rendered prompts from stdin and takes the model file path as its only argument. Separate multiple prompts with NUL bytes; it writes one decimal token count per prompt, in input order, with one count per line. Errors go to stderr without prompt text or file paths.

It loads the model with `vocab_only=true`, so model weights are not loaded and no generation runs. For each prompt, it formats one user message with `common_chat_format_single`, an empty history, an assistant generation prompt, and `use_jinja=false`, matching the pinned MTMD CLI path. Tokenization parses special tokens and applies the vocabulary's BOS and EOS settings. The `<__media__>` marker is rejected because this helper has no image input.

## Runtime prompt handling

The runtime expands backslash escapes in `--file` prompts by default. Scene-planning invocations pass `--no-escape` so JSON escapes and special-token-like text reach chat formatting unchanged. The counter and runtime use the same model-selected chat template and `common_chat_format_single` path. Both tokenize with special-token parsing enabled and apply the vocabulary's BOS and EOS rules.

## Build

Use a clean Git checkout of llama.cpp at commit `1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e`. The wrapper checks the commit and checkout state, and it does not fetch dependencies.

```sh
cmake -S native/llama-token-counter -B build/llama-token-counter \
  -DLLAMA_CPP_SOURCE_DIR=/path/to/llama.cpp
cmake --build build/llama-token-counter \
  --target media-generation-llama-vocab-counter
```

The target builds `llama-common`, `llama`, and their required libraries. It disables llama.cpp tools, tests, examples, server, OpenSSL, Curl, LLGuidance, and optional GPU backends.

## Run

```sh
build/llama-token-counter/bin/media-generation-llama-vocab-counter \
  /path/to/model.gguf < /path/to/rendered-prompt.txt
```

The model path is an argument; prompt text is read only from stdin. The helper suppresses llama.cpp and ggml logs.
