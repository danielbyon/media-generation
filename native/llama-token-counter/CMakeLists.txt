cmake_minimum_required(VERSION 3.14)
project(media_generation_llama_vocab_counter LANGUAGES C CXX)

set(LLAMA_CPP_PINNED_COMMIT "1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e")
set(LLAMA_CPP_SOURCE_DIR "" CACHE PATH "Path to the pinned llama.cpp checkout")

if(NOT LLAMA_CPP_SOURCE_DIR)
    message(FATAL_ERROR "Set LLAMA_CPP_SOURCE_DIR to a clean checkout of the pinned llama.cpp commit")
endif()

get_filename_component(LLAMA_CPP_SOURCE_DIR "${LLAMA_CPP_SOURCE_DIR}" REALPATH)
if(NOT EXISTS "${LLAMA_CPP_SOURCE_DIR}/CMakeLists.txt"
   OR NOT EXISTS "${LLAMA_CPP_SOURCE_DIR}/include/llama.h"
   OR NOT EXISTS "${LLAMA_CPP_SOURCE_DIR}/common/chat.h")
    message(FATAL_ERROR "LLAMA_CPP_SOURCE_DIR does not contain the required llama.cpp sources")
endif()

find_package(Git REQUIRED)
execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE LLAMA_CPP_HEAD
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE LLAMA_CPP_GIT_RESULT
    ERROR_QUIET
)
if(NOT LLAMA_CPP_GIT_RESULT EQUAL 0
   OR NOT "${LLAMA_CPP_HEAD}" STREQUAL "${LLAMA_CPP_PINNED_COMMIT}")
    message(FATAL_ERROR "LLAMA_CPP_SOURCE_DIR must be at the pinned llama.cpp commit")
endif()

execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_SOURCE_DIR}" status --porcelain --untracked-files=all
    OUTPUT_VARIABLE LLAMA_CPP_STATUS
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE LLAMA_CPP_STATUS_RESULT
    ERROR_QUIET
)
if(NOT LLAMA_CPP_STATUS_RESULT EQUAL 0 OR NOT "${LLAMA_CPP_STATUS}" STREQUAL "")
    message(FATAL_ERROR "LLAMA_CPP_SOURCE_DIR must be clean")
endif()

# Keep configuration focused on the helper and its linked libraries.
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_WEBUI OFF CACHE BOOL "" FORCE)
set(LLAMA_TOOLS_INSTALL OFF CACHE BOOL "" FORCE)
set(LLAMA_TESTS_INSTALL OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_LLGUIDANCE OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_SYCL OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL OFF CACHE BOOL "" FORCE)

add_subdirectory(
    "${LLAMA_CPP_SOURCE_DIR}"
    "${CMAKE_BINARY_DIR}/llama.cpp"
    EXCLUDE_FROM_ALL
)

if(NOT TARGET llama-common)
    message(FATAL_ERROR "The pinned llama.cpp checkout did not define llama-common")
endif()

add_executable(media-generation-llama-vocab-counter vocab_counter.cpp)
target_link_libraries(media-generation-llama-vocab-counter PRIVATE llama-common)
set_target_properties(media-generation-llama-vocab-counter PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

include(CTest)
if(BUILD_TESTING)
    set(TOKENIZER_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
    add_test(
        NAME llama-vocab-counter-special-token-count
        COMMAND "${CMAKE_COMMAND}"
            "-DCOUNTER=$<TARGET_FILE:media-generation-llama-vocab-counter>"
            "-DMODEL=${TOKENIZER_FIXTURE_DIR}/llama-spm-chat-template.gguf"
            "-DINPUT=${TOKENIZER_FIXTURE_DIR}/counter-special-token.txt"
            "-DEXPECTED_COUNTS=16"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify-counter.cmake"
    )
    add_test(
        NAME llama-vocab-counter-multiple-prompt-counts
        COMMAND "${CMAKE_COMMAND}"
            "-DCOUNTER=$<TARGET_FILE:media-generation-llama-vocab-counter>"
            "-DMODEL=${TOKENIZER_FIXTURE_DIR}/llama-spm-chat-template.gguf"
            "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/counter-multiple-prompts.bin"
            "-DEXPECTED_COUNTS=16,17"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify-counter.cmake"
    )
endif()
