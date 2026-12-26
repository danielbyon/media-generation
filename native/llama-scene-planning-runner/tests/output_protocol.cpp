#include "runner_protocol.h"

#include <iostream>
#include <sstream>
#include <string>

int main() {
    std::string response;
    if (!media_generation::append_response_piece(response, "{\"status\":")) {
        return 1;
    }
    if (!media_generation::append_response_piece(response, "\"refused\",\"reason\":")) {
        return 1;
    }
    if (!media_generation::append_response_piece(response, "\"synthetic\"}")) {
        return 1;
    }

    std::ostringstream output;
    std::ostringstream diagnostics;
    if (!media_generation::write_single_json_document(output, response)) {
        return 1;
    }
    media_generation::write_diagnostic(diagnostics, "synthetic diagnostic\n");
    if (output.str() != "{\"status\":\"refused\",\"reason\":\"synthetic\"}\n") {
        std::cerr << "response bytes were changed or decorated\n";
        return 1;
    }
    if (diagnostics.str() != "synthetic diagnostic\n") {
        std::cerr << "diagnostic output was not kept separate\n";
        return 1;
    }

    std::string maximum_response(media_generation::kMaximumResponseBytes, 'x');
    std::ostringstream maximum_output;
    if (!media_generation::write_single_json_document(maximum_output, maximum_response)
        || maximum_output.str().size() != 1024 * 1024) {
        std::cerr << "maximum response plus newline exceeded the capture limit\n";
        return 1;
    }

    std::string oversized(media_generation::kMaximumResponseBytes + 1, 'x');
    if (media_generation::append_response_piece(response, oversized)) {
        std::cerr << "response byte limit was not enforced\n";
        return 1;
    }
    return 0;
}
