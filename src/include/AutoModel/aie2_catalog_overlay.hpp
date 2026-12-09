/// \file aie2_catalog_overlay.hpp
/// \brief Runtime overlay loader for VeloceNPU AIE2 catalog and download metadata.
/// \note Keeps upstream `model_list.json` and `model_info.json` unmodified while
///       preserving AIE2 platform admissions and AIE2-only multimodal models as
///       first-class built-in entries.
#pragma once

#include "nlohmann/json.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace flm::aie2_catalog {

namespace detail {

inline std::filesystem::path path_from_utf8(const std::string& encoded) {
    return std::filesystem::path(std::u8string(
        reinterpret_cast<const char8_t*>(encoded.data()),
        reinterpret_cast<const char8_t*>(encoded.data() + encoded.size())));
}

inline std::filesystem::path sibling_overlay_path(const std::string& base_path,
                                                  std::string_view expected_filename,
                                                  std::string_view overlay_filename) {
    const std::filesystem::path base = path_from_utf8(base_path);
    if (base.filename().string() != expected_filename) {
        return {};
    }
    const std::filesystem::path parent = base.parent_path();
    return parent.empty() ? std::filesystem::path(overlay_filename)
                          : (parent / overlay_filename);
}

}  // namespace detail

/// \brief Merge a parsed `model_list_aie2.json` document into a parsed `model_list.json` document.
/// \note Upstream entries always take precedence on tag collisions; missing upstream targets in
///       `admit_platforms` or `field_patches` are skipped gracefully.
inline bool apply_aie2_catalog_overlay_doc(nlohmann::json& config,
                                           const nlohmann::json& overlay) {
    if (!config.is_object() || !config.contains("models") || !config["models"].is_object()) {
        return false;
    }
    if (!overlay.is_object()) {
        throw std::runtime_error("AIE2 catalog overlay must be a JSON object");
    }
    const auto ver_it = overlay.find("schema_version");
    const bool ver_ok = (ver_it != overlay.end()) &&
        ((ver_it->is_number_unsigned() && ver_it->get<uint64_t>() == 1ull) ||
         (ver_it->is_number_integer() && ver_it->get<int64_t>() == 1ll));
    if (!ver_ok) {
        throw std::runtime_error("AIE2 catalog overlay must use schema_version 1");
    }

    auto& models = config["models"];

    if (const auto admit_it = overlay.find("admit_platforms");
        admit_it != overlay.end() && admit_it->is_object()) {
        for (const auto& [platform_name, tags] : admit_it->items()) {
            if (!tags.is_array()) continue;
            for (const auto& tag_val : tags) {
                if (!tag_val.is_string()) continue;
                const std::string& tag = tag_val.get_ref<const std::string&>();
                const auto colon = tag.find(':');
                if (colon == std::string::npos) continue;
                const std::string family = tag.substr(0, colon);
                const std::string size = tag.substr(colon + 1);
                auto fam_it = models.find(family);
                if (fam_it == models.end() || !fam_it->is_object()) continue;
                auto entry_it = fam_it->find(size);
                if (entry_it == fam_it->end() || !entry_it->is_object()) continue;
                auto plat_it = entry_it->find("supported_platforms");
                if (plat_it == entry_it->end() || !plat_it->is_array()) continue;
                const bool already_present = std::any_of(
                    plat_it->begin(), plat_it->end(),
                    [&](const nlohmann::json& p) {
                        return p.is_string() && p.get_ref<const std::string&>() == platform_name;
                    });
                if (!already_present) {
                    plat_it->push_back(platform_name);
                }
            }
        }
    }

    if (const auto patch_it = overlay.find("field_patches");
        patch_it != overlay.end() && patch_it->is_object()) {
        for (const auto& [tag, patch] : patch_it->items()) {
            if (!patch.is_object()) continue;
            const auto colon = tag.find(':');
            if (colon == std::string::npos) continue;
            const std::string family = tag.substr(0, colon);
            const std::string size = tag.substr(colon + 1);
            auto fam_it = models.find(family);
            if (fam_it == models.end() || !fam_it->is_object()) continue;
            auto entry_it = fam_it->find(size);
            if (entry_it == fam_it->end() || !entry_it->is_object()) continue;
            entry_it->merge_patch(patch);
        }
    }

    if (const auto add_it = overlay.find("models");
        add_it != overlay.end() && add_it->is_object()) {
        for (const auto& [family, sizes] : add_it->items()) {
            if (!sizes.is_object()) continue;
            if (!models.contains(family) || !models[family].is_object()) {
                models[family] = nlohmann::json::object();
            }
            for (const auto& [size, entry] : sizes.items()) {
                if (!entry.is_object()) continue;
                if (!models[family].contains(size)) {
                    models[family][size] = entry;
                }
            }
        }
    }

    return true;
}

/// \brief Load and merge sibling `model_list_aie2.json` alongside `model_list.json` when present.
inline bool apply_aie2_catalog_overlay(nlohmann::json& config,
                                       const std::string& list_path) {
    const std::filesystem::path overlay_path =
        detail::sibling_overlay_path(list_path, "model_list.json", "model_list_aie2.json");
    if (overlay_path.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(overlay_path, ec) || ec) return false;
    std::ifstream stream(overlay_path);
    if (!stream.is_open()) return false;
    nlohmann::json overlay;
    try {
        overlay = nlohmann::json::parse(stream);
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error("Cannot parse AIE2 catalog overlay '" +
                                 overlay_path.string() + "': " + e.what());
    }
    return apply_aie2_catalog_overlay_doc(config, overlay);
}

/// \brief Merge a parsed `model_info_aie2.json` document into `model_info.json` metadata.
/// \note Upstream keys always take precedence when both files define the same key.
inline bool apply_aie2_model_info_overlay_doc(nlohmann::json& metadata,
                                              const nlohmann::json& overlay) {
    if (!metadata.is_object() || !overlay.is_object()) {
        return false;
    }
    for (const auto& [key, records] : overlay.items()) {
        if (!metadata.contains(key)) {
            metadata[key] = records;
        }
    }
    return true;
}

/// \brief Load and merge sibling `model_info_aie2.json` alongside `model_info.json` when present.
inline bool apply_aie2_model_info_overlay(nlohmann::json& metadata,
                                          const std::string& info_path) {
    const std::filesystem::path overlay_path =
        detail::sibling_overlay_path(info_path, "model_info.json", "model_info_aie2.json");
    if (overlay_path.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(overlay_path, ec) || ec) return false;
    std::ifstream stream(overlay_path);
    if (!stream.is_open()) return false;
    nlohmann::json overlay;
    try {
        overlay = nlohmann::json::parse(stream);
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error("Cannot parse AIE2 model info overlay '" +
                                 overlay_path.string() + "': " + e.what());
    }
    return apply_aie2_model_info_overlay_doc(metadata, overlay);
}

}  // namespace flm::aie2_catalog
