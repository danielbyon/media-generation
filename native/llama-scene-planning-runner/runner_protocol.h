#pragma once

#include <cstddef>
#include <ostream>
#include <string>
#include <string_view>

namespace media_generation {

inline constexpr std::size_t kMaximumResponseBytes = 1024 * 1024 - 1;

inline bool append_response_piece(std::string &response, std::string_view piece) {
    if (response.size() > kMaximumResponseBytes
        || piece.size() > kMaximumResponseBytes - response.size()) {
        return false;
    }
    response.append(piece.data(), piece.size());
    return true;
}

inline bool write_single_json_document(std::ostream &output, std::string_view response) {
    if (response.size() > kMaximumResponseBytes) {
        return false;
    }
    output.write(response.data(), static_cast<std::streamsize>(response.size()));
    output.put('\n');
    return static_cast<bool>(output);
}

inline void write_diagnostic(std::ostream &diagnostics, std::string_view message) {
    diagnostics.write(message.data(), static_cast<std::streamsize>(message.size()));
    diagnostics.flush();
}

}  // namespace media_generation
