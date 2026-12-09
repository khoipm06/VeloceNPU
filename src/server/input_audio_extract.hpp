/// \file input_audio_extract.hpp
/// \brief Validation and extraction of OpenAI-style `input_audio` content items.
#pragma once

#include "nlohmann/json.hpp"
#include "utils/debug_utils.hpp"

#include <string>
#include <utility>

namespace flm::server {

/// \brief Validate an `input_audio` message content part and append non-empty base64 audio to `merged_audio`.
/// \return true on success (including empty audio skipped with a warning), false with `error_out` populated on invalid schema.
template <class JsonT, class AudioSeqT>
inline bool extract_input_audio_base64(const JsonT& content_item,
                                       AudioSeqT& merged_audio,
                                       std::string& error_out) {
    if (!content_item.is_object() || !content_item.contains("input_audio") || !content_item["input_audio"].is_object()) {
        error_out = "'input_audio' must be an object";
        return false;
    }
    const auto& audio_obj = content_item["input_audio"];
    if (!audio_obj.contains("data") || !audio_obj["data"].is_string()) {
        error_out = "'input_audio.data' is missing or not a string";
        return false;
    }
    std::string audio_base64 = audio_obj["data"].template get<std::string>();
    if (audio_base64.empty()) {
        header_print("Warning", "Empty audio, skipping this audio.");
        return true;
    }
    merged_audio.push_back(std::move(audio_base64));
    return true;
}

}  // namespace flm::server
