# Scene-planning runner

This target is a TEXT-only entry point for `scene-planning/v1`. It uses the
pinned llama.cpp checkout's chat-template, tokenizer, grammar, and sampler
APIs. It does not modify llama.cpp source.

The runner disables the upstream warmup decode so it can check the exact schema
grammar before prompt evaluation. It uses the pinned MTMD profile's `0.2`
sampling temperature.

The runner accepts the local model, prompt file, schema file, 4,096-token
context, 512-token output cap, offline mode, and single-turn flags. It rejects
remote model references, images, projector paths, and a schema grammar that
the grammar sampler cannot initialize. Prompt tokens are decoded in batches no
larger than the context's batch limit, with logits requested for the final
prompt token only. Generated response bytes go to stdout with one trailing
newline; llama.cpp diagnostics go to stderr. The runner limits response
content to one byte below 1 MiB, leaving room for the trailing newline inside
the application's 1 MiB capture limit. The application remains responsible for
checking that the response is complete and valid under the schema, including
rules the upstream grammar converter does not enforce, and for controlling the
one allowed repair attempt.

Build from a clean llama.cpp checkout at
`1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e`:

```sh
cmake -S native/llama-scene-planning-runner \
  -B build/scene-planning-runner \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_SOURCE_DIR="$PWD/build/llama.cpp" \
  -DBUILD_TESTING=ON
cmake --build build/scene-planning-runner --parallel 8
ctest --test-dir build/scene-planning-runner --output-on-failure
```

CMake verifies the upstream commit and requires a clean checkout. It builds
static libraries, enables the Metal backend, disables native CPU tuning, and
turns off curl, OpenSSL, CUDA, Vulkan, SYCL, OpenCL, server, web UI, and upstream
tool targets. The three CTests load only the repository's synthetic
vocabulary-only GGUF. They check exact schema grammar initialization and
rejection of invalid grammar, chat formatting and token parity for escaped and
whitespace-bearing prompts, prompt batching at the app's 3,584-token limit, and
the stdout/stderr boundary. They do not load the selected model or generate a
response.

The prospective binary digest and source-version pin live in
`media_generation/privacy.py`. A change to either requires a new build identity
and matching runtime evidence. The top-level registered adapter version and
the ordinary TEXT and VISION runtime stay on the existing MTMD contract.
