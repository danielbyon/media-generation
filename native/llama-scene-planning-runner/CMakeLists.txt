cmake_minimum_required(VERSION 3.14)
project(media_generation_llama_scene_planner LANGUAGES C CXX)

set(LLAMA_CPP_PINNED_COMMIT "1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e")
set(LLAMA_CPP_SOURCE_DIR "" CACHE PATH "Path to the pinned llama.cpp checkout")
if(NOT LLAMA_CPP_SOURCE_DIR)
    message(FATAL_ERROR "Set LLAMA_CPP_SOURCE_DIR to the clean pinned llama.cpp checkout")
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
execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_SOURCE_DIR}" status --porcelain --untracked-files=all
    OUTPUT_VARIABLE LLAMA_CPP_STATUS
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE LLAMA_CPP_STATUS_RESULT
    ERROR_QUIET
)
if(NOT LLAMA_CPP_GIT_RESULT EQUAL 0
   OR NOT "${LLAMA_CPP_HEAD}" STREQUAL "${LLAMA_CPP_PINNED_COMMIT}"
   OR NOT LLAMA_CPP_STATUS_RESULT EQUAL 0
   OR NOT "${LLAMA_CPP_STATUS}" STREQUAL "")
    message(FATAL_ERROR "LLAMA_CPP_SOURCE_DIR must be the clean pinned llama.cpp checkout")
endif()

set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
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
set(GGML_METAL ON CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_SYCL OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_CPP_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)
if(NOT TARGET llama-common)
    message(FATAL_ERROR "The pinned llama.cpp checkout did not define llama-common")
endif()

add_executable(media-generation-llama-scene-planner scene_planner.cpp)
target_link_libraries(media-generation-llama-scene-planner PRIVATE llama-common)
set_target_properties(media-generation-llama-scene-planner PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

add_executable(scene-planning-grammar-init-test tests/grammar_init.cpp)
target_link_libraries(scene-planning-grammar-init-test PRIVATE llama-common)
target_include_directories(scene-planning-grammar-init-test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(scene-planning-grammar-init-test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

add_executable(scene-planning-prompt-parity-test tests/prompt_parity.cpp)
target_link_libraries(scene-planning-prompt-parity-test PRIVATE llama-common)
target_include_directories(scene-planning-prompt-parity-test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(scene-planning-prompt-parity-test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

add_executable(scene-planning-output-protocol-test tests/output_protocol.cpp)
target_link_libraries(scene-planning-output-protocol-test PRIVATE llama-common)
target_include_directories(scene-planning-output-protocol-test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(scene-planning-output-protocol-test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

include(CTest)
if(BUILD_TESTING)
    set(SYNTHETIC_MODEL "${CMAKE_CURRENT_SOURCE_DIR}/../llama-token-counter/tests/fixtures/llama-spm-chat-template.gguf")
    set(SCENE_PLANNING_SCHEMA "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/scene-planning-v1.schema.json")
    add_test(
        NAME scene-planning-startup-profile-and-grammar-fail-closed
        COMMAND "$<TARGET_FILE:scene-planning-grammar-init-test>" "${SYNTHETIC_MODEL}" "${SCENE_PLANNING_SCHEMA}"
    )
    add_test(
        NAME scene-planning-prompt-token-parity-and-batch-boundaries
        COMMAND "$<TARGET_FILE:scene-planning-prompt-parity-test>" "${SYNTHETIC_MODEL}"
    )
    add_test(
        NAME scene-planning-output-capture-preserves-bytes-and-stream-boundary
        COMMAND "$<TARGET_FILE:scene-planning-output-protocol-test>"
    )
endif()
