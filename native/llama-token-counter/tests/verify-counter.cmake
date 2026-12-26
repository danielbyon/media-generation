foreach(required COUNTER MODEL INPUT EXPECTED_COUNTS)
    if(NOT DEFINED ${required})
        message(FATAL_ERROR "Missing ${required} for the vocabulary counter check")
    endif()
endforeach()

execute_process(
    COMMAND "${COUNTER}" "${MODEL}"
    INPUT_FILE "${INPUT}"
    OUTPUT_VARIABLE actual
    ERROR_VARIABLE diagnostics
    RESULT_VARIABLE result
)
if(NOT result STREQUAL "0")
    message(FATAL_ERROR "Vocabulary counter exited ${result}: ${diagnostics}")
endif()
string(REPLACE "," "\n" expected_counts_output "${EXPECTED_COUNTS}")
set(expected_counts_output "${expected_counts_output}\n")
if(NOT actual STREQUAL "${expected_counts_output}")
    message(FATAL_ERROR "Expected token counts ${EXPECTED_COUNTS}, received '${actual}'")
endif()
