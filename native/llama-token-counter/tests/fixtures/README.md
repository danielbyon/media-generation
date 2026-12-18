# Vocabulary counter regression fixture

The GGUF fixture is based on [`models/ggml-vocab-llama-spm.gguf`](https://github.com/ggml-org/llama.cpp/blob/1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e/models/ggml-vocab-llama-spm.gguf)
from llama.cpp commit `1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e`. The source
file is 723,869 bytes with SHA-256
`16c3724582d59aa8bf84711894e833f916ee46a31d80e21312759c48bf8d0e69`. It has
tokenizer vocabulary metadata and no model weights. The checked-in fixture adds
the chat template in `llama-spm-chat-template.jinja`. The resulting
`llama-spm-chat-template.gguf` has SHA-256
`dd3648b65e7b306bb6ec12b68467b3375c2a09e92bf34e1f30b164b72500d3d8`.

The CTest feeds `counter-special-token.txt` to the native counter. The input
contains the Llama sentencepiece spellings `<s>` and `</s>`, and the expected
count of 16 covers the legacy chat formatter, special-token parsing, and the
fixture's BOS and EOS settings. The test uses the pinned llama.cpp sources and
does not generate a model response.

To recreate the fixture, set `LLAMA_CPP_SOURCE` to the pinned llama.cpp
checkout and run this command from the media-generation repository root:

```sh
LLAMA_CPP_SOURCE=/path/to/llama.cpp
python3 "$LLAMA_CPP_SOURCE/gguf-py/gguf/scripts/gguf_new_metadata.py" \
  "$LLAMA_CPP_SOURCE/models/ggml-vocab-llama-spm.gguf" \
  native/llama-token-counter/tests/fixtures/llama-spm-chat-template.gguf \
  --chat-template-file \
  native/llama-token-counter/tests/fixtures/llama-spm-chat-template.jinja \
  --force
```

The resulting fixture checks the native counter code path. Production
qualification still binds the selected runtime and model identities.

`counter-multiple-prompts.bin` contains two UTF-8 prompts separated by a NUL
byte. Its CTest case checks that the helper returns both token counts in order.
