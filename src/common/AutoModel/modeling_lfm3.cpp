/// \file modeling_lfm3.cpp
/// \brief LFM3 class (text, LFM3-VL, LFM3-Audio, and LFM3-Omni).
/// \note LiquidAI LFM3: ChatML, `<think>` opened by the template when thinking is on, Qwen-style XML tool calls,
///       plus native vision and audio encoders with content-hashed prompt reuse.

#include "AutoModel/modeling_lfm3.hpp"
#include "chat/tool_images.hpp"
#include "prompt_reuse.hpp"
#include "models/lfm3/flm/aie2p/lfm3_npu.hpp"
#include "models/lfm3/lfm3_media_preprocess.hpp"
#include "models/lfm3/lfm3_q4nx_convert.hpp"
#include "utils/utils.hpp"
#include "metrices.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int read_nested_int(const nlohmann::json& root, const char* key, int dflt) {
    if (root.contains(key) && root[key].is_number_integer()) {
        return root[key].get<int>();
    }
    if (root.contains("text_config") && root["text_config"].is_object() &&
        root["text_config"].contains(key) && root["text_config"][key].is_number_integer()) {
        return root["text_config"][key].get<int>();
    }
    if (root.contains("lfm") && root["lfm"].is_object() &&
        root["lfm"].contains(key) && root["lfm"][key].is_number_integer()) {
        return root["lfm"][key].get<int>();
    }
    return dflt;
}

std::string read_token_string(const nlohmann::json& val) {
    if (val.is_string()) {
        return val.get<std::string>();
    }
    if (val.is_object() && val.contains("content") && val["content"].is_string()) {
        return val["content"].get<std::string>();
    }
    return std::string();
}

uint64_t hash_vision_image(const flm::lfm3::VisionImageInput& img) {
    const uint64_t h = flm::lfm3::lfm3_media_content_hash(
        0xcbf29ce484222325ull, img.grid_h, img.grid_w,
        img.patches.data(), img.patches.size() * sizeof(uint16_t));
    return h != 0 ? h : 1ull; // 0 means "not hashed" in prompt_reuse
}

uint64_t hash_audio_clip(const flm::lfm3::AudioClipInput& clip) {
    const uint64_t h = flm::lfm3::lfm3_media_content_hash(
        0x84222325cbf29ce4ull, clip.num_mel_bins, clip.num_frames,
        clip.mel_features.data(), clip.mel_features.size() * sizeof(float));
    return h != 0 ? h : 1ull; // 0 means "not hashed" in prompt_reuse
}

}  // namespace

/************              LFM3 family            **************/
LFM3::LFM3(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "LFM3") {}

void LFM3::configure_multimodal(const json& model_info) {
    this->has_vision_encoder = false;
    this->has_audio_encoder = false;
    this->image_token_id = 125030;
    this->audio_token_id = 125031;

    // Reset processor defaults before reading checkpoint metadata
    this->vision_patch_size = 16;
    this->vision_temporal_patch_size = 2;
    this->vision_merge_size = 2;
    this->vision_shortest_edge = 65536;
    this->vision_longest_edge = 1048576;
    this->vision_rescale_factor = 1.0f / 255.0f;
    this->vision_image_mean = 0.5f;
    this->vision_image_std = 0.5f;

    this->audio_sample_rate = 16000;
    this->audio_n_mels = 128;
    this->audio_n_fft = 400;
    this->audio_hop_length = 160;
    this->audio_win_length = 400;
    this->audio_log_floor = -12.0f;
    this->audio_norm_offset = 4.0f;
    this->audio_norm_divisor = 4.0f;
    this->audio_encoder_stride = 8;
    this->audio_window_.clear();
    this->audio_mel_filters_.clear();
    this->vision_b64_cache_.clear();
    this->audio_b64_cache_.clear();

    if (!this->lm_config) return;
    const auto& jc = this->lm_config->_json_config;

    this->image_token_id = read_nested_int(jc, "image_token_id", this->image_token_id);
    this->audio_token_id = read_nested_int(jc, "audio_token_id", this->audio_token_id);

    this->has_vision_encoder = (jc.contains("vision_config") && jc["vision_config"].is_object()) ||
                               model_info.value("vlm", false);
    this->has_audio_encoder = (jc.contains("audio_encoder_config") && jc["audio_encoder_config"].is_object()) ||
                              (jc.contains("encoder") && jc["encoder"].is_object()) ||
                              model_info.value("asr", false);

    if (jc.contains("vision_config") && jc["vision_config"].is_object()) {
        const auto& vc = jc["vision_config"];
        this->vision_patch_size = cfg_get<int>(vc, "patch_size", this->vision_patch_size);
        this->vision_temporal_patch_size = cfg_get<int>(vc, "temporal_patch_size", this->vision_temporal_patch_size);
        this->vision_merge_size = cfg_get<int>(vc, "spatial_merge_size", this->vision_merge_size);
    }

    if (jc.contains("processor_config") && jc["processor_config"].is_object()) {
        const auto& pc = jc["processor_config"];
        if (pc.contains("image_processor") && pc["image_processor"].is_object()) {
            const auto& ip = pc["image_processor"];
            this->vision_patch_size = cfg_get<int>(ip, "patch_size", this->vision_patch_size);
            this->vision_temporal_patch_size = cfg_get<int>(ip, "temporal_patch_size", this->vision_temporal_patch_size);
            this->vision_merge_size = cfg_get<int>(ip, "merge_size", this->vision_merge_size);
            this->vision_rescale_factor = cfg_get<float>(ip, "rescale_factor", this->vision_rescale_factor);
            if (ip.contains("image_mean") && ip["image_mean"].is_array() && !ip["image_mean"].empty() &&
                ip["image_mean"][0].is_number()) {
                this->vision_image_mean = ip["image_mean"][0].get<float>();
            }
            if (ip.contains("image_std") && ip["image_std"].is_array() && !ip["image_std"].empty() &&
                ip["image_std"][0].is_number()) {
                const float s = ip["image_std"][0].get<float>();
                if (s > 0.0f) this->vision_image_std = s;
            }
            if (ip.contains("size") && ip["size"].is_object()) {
                const auto& sz = ip["size"];
                this->vision_shortest_edge = cfg_get<int>(sz, "shortest_edge", this->vision_shortest_edge);
                const int cfg_longest = cfg_get<int>(sz, "longest_edge", this->vision_longest_edge);
                // Keep default max pixels bounded at 1024x1024 (1024 vision tokens) so a single 4K photo
                // never overflows a 4096-token context window while preserving high visual acuity.
                this->vision_longest_edge = std::max(this->vision_shortest_edge, std::min(cfg_longest, 1048576));
            }
        }
        if (pc.contains("feature_extractor") && pc["feature_extractor"].is_object()) {
            const auto& fe = pc["feature_extractor"];
            this->audio_sample_rate = cfg_get<int>(fe, "sampling_rate", this->audio_sample_rate);
            this->audio_n_mels = cfg_get<int>(fe, "feature_size", this->audio_n_mels);
            this->audio_n_fft = cfg_get<int>(fe, "n_fft", this->audio_n_fft);
            this->audio_hop_length = cfg_get<int>(fe, "hop_length", this->audio_hop_length);
            this->audio_win_length = cfg_get<int>(fe, "win_length", this->audio_win_length);
            this->audio_log_floor = cfg_get<float>(fe, "log_floor", this->audio_log_floor);
            this->audio_norm_offset = cfg_get<float>(fe, "normalization_offset", this->audio_norm_offset);
            this->audio_norm_divisor = cfg_get<float>(fe, "normalization_divisor", this->audio_norm_divisor);
            this->audio_encoder_stride = cfg_get<int>(fe, "encoder_stride", this->audio_encoder_stride);
        }
    }

    // Legacy LFM3-Audio-2B stores preprocessing parameters directly under config.json["preprocessor"].
    if (jc.contains("preprocessor") && jc["preprocessor"].is_object()) {
        const auto& pp = jc["preprocessor"];
        this->audio_sample_rate = cfg_get<int>(pp, "sample_rate", this->audio_sample_rate);
        this->audio_n_mels = cfg_get<int>(pp, "n_mels", this->audio_n_mels);
        this->audio_n_fft = cfg_get<int>(pp, "n_fft", this->audio_n_fft);
        this->audio_hop_length = cfg_get<int>(pp, "hop_length", this->audio_hop_length);
        this->audio_win_length = cfg_get<int>(pp, "win_length", this->audio_win_length);
        this->audio_log_floor = cfg_get<float>(pp, "logmel_floor", this->audio_log_floor);
        if (pp.contains("normalization") && pp["normalization"].is_object()) {
            this->audio_norm_offset = cfg_get<float>(pp["normalization"], "offset", this->audio_norm_offset);
            this->audio_norm_divisor = cfg_get<float>(pp["normalization"], "divisor", this->audio_norm_divisor);
        }
    }
}

void LFM3::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    // Convert official HuggingFace BF16 safetensors checkpoints into canonical Q4NX atomically on first load.
    {
        flm::lfm3::ConvertOptions conv_opts;
        if (const char* e = std::getenv("FLM_LFM3_MM_BF16"); e && std::atoi(e) != 0) {
            conv_opts.multimodal_bf16 = true;
        }
        flm::lfm3::ConvertStats conv_stats{};
        if (flm::lfm3::ensure_lfm3_q4nx_ready(model_path, conv_opts, &conv_stats)) {
            header_print("FLM", "Converted LFM3 checkpoint to model.q4nx (" +
                         std::to_string(conv_stats.tensors_written) + " tensors, " +
                         std::to_string(conv_stats.output_bytes / (1024 * 1024)) + " MiB" +
                         (conv_stats.has_vision ? ", vision" : "") +
                         (conv_stats.has_audio ? ", audio" : "") + ")");
        }
    }

    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->configure_multimodal(model_info);
    this->setup_tokenizer(model_path);
    this->sampler.reset();
    this->enable_think = (model_info.contains("details") && model_info["details"].is_object())
                             ? model_info["details"].value("think", true)
                             : model_info.value("think", true);

    // LiquidAI's recommendation for chat, tool use and agents: temperature 0.1, top_k 50, repetition_penalty 1.1
    // (no top_p / min_p filtering)
    sampler_config config;
    config.top_k = 50;
    config.top_p = 1.0f;
    config.min_p = 0.0f;
    config.temperature = 0.1f;
    config.rep_penalty = 1.1f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    _prefix_attach(lm_engine, lfm3_npu_state_api(lm_engine),
                   this->has_vision_encoder ? this->image_token_id : -1,
                   this->has_audio_encoder ? this->audio_token_id : -1);
}

void LFM3::setup_tokenizer(std::string model_path) {
    const std::string tokenizer_config_path = (std::filesystem::path(model_path) / "tokenizer_config.json").string();
    std::ifstream fs_config(tokenizer_config_path, std::ios::in | std::ios::binary);
    if (!fs_config.is_open()) {
        throw std::runtime_error("Cannot open " + tokenizer_config_path);
    }
    const std::string data_config((std::istreambuf_iterator<char>(fs_config)), std::istreambuf_iterator<char>());
    auto tokenizer_config = nlohmann::json::parse(data_config);

    const bool has_bos_id = !tokenizer_config.contains("bos_token") || tokenizer_config["bos_token"].is_null() ||
                            (tokenizer_config.contains("bos_token_id") && tokenizer_config["bos_token_id"].is_number_integer());
    const bool has_eos_array = tokenizer_config.contains("eos_token_id") && tokenizer_config["eos_token_id"].is_array();

    if (has_bos_id && has_eos_array) {
        this->_shared_setup_tokenizer(model_path);
        this->tokenizer->is_doubled_encoded = true;
        return;
    }

    // Upstream HuggingFace LFM3-VL / LFM3-Audio / LFM3-Omni tokenizer_config.json names bos_token / eos_token
    // without integer bos_token_id / eos_token_id; resolve them from config.json or the tokenizer vocabulary.
    this->has_bos_token = tokenizer_config.contains("bos_token") && !tokenizer_config["bos_token"].is_null();
    const std::string bos_str = this->has_bos_token ? read_token_string(tokenizer_config["bos_token"]) : std::string();
    if (this->has_bos_token && bos_str.empty()) {
        throw std::runtime_error("bos_token has unsupported format in " + tokenizer_config_path);
    }

    if (!tokenizer_config.contains("eos_token") || tokenizer_config["eos_token"].is_null()) {
        throw std::runtime_error("eos_token is missing or null in " + tokenizer_config_path);
    }
    this->eos_token = read_token_string(tokenizer_config["eos_token"]);
    if (this->eos_token.empty()) {
        throw std::runtime_error("eos_token has unsupported format in " + tokenizer_config_path);
    }

    const std::filesystem::path tmpl_path = std::filesystem::path(model_path) / "chat_template.jinja";
    std::string chat_template;
    if (std::filesystem::exists(tmpl_path)) {
        std::ifstream fs_tmpl(tmpl_path, std::ios::in | std::ios::binary);
        chat_template.assign((std::istreambuf_iterator<char>(fs_tmpl)), std::istreambuf_iterator<char>());
    } else if (tokenizer_config.contains("chat_template") && tokenizer_config["chat_template"].is_string()) {
        chat_template = tokenizer_config["chat_template"].get<std::string>();
    } else {
        throw std::runtime_error("No chat_template.jinja and no chat_template in " + tokenizer_config_path);
    }

    this->chat_tmpl = std::make_unique<minja::chat_template>(chat_template, bos_str, this->eos_token);

    if (this->has_bos_token) {
        int resolved_bos = -1;
        if (tokenizer_config.contains("bos_token_id") && tokenizer_config["bos_token_id"].is_number_integer()) {
            resolved_bos = tokenizer_config["bos_token_id"].get<int>();
        } else if (this->lm_config) {
            resolved_bos = read_nested_int(this->lm_config->_json_config, "bos_token_id", -1);
        }
        if (resolved_bos < 0) {
            const auto ids = this->tokenizer->encode(bos_str);
            if (!ids.empty()) resolved_bos = ids.back();
        }
        if (resolved_bos < 0) {
            throw std::runtime_error("Failed to resolve bos_token_id for " + bos_str);
        }
        this->bos_token_id = resolved_bos;
    } else {
        this->bos_token_id = -1;
    }

    this->eos_token_ids.clear();
    if (tokenizer_config.contains("eos_token_id") && tokenizer_config["eos_token_id"].is_array()) {
        for (const auto& t : tokenizer_config["eos_token_id"]) {
            if (t.is_number_integer()) this->eos_token_ids.push_back(t.get<int>());
        }
    } else if (tokenizer_config.contains("eos_token_id") && tokenizer_config["eos_token_id"].is_number_integer()) {
        this->eos_token_ids.push_back(tokenizer_config["eos_token_id"].get<int>());
    } else if (this->lm_config) {
        const int cfg_eos = read_nested_int(this->lm_config->_json_config, "eos_token_id", -1);
        if (cfg_eos >= 0) this->eos_token_ids.push_back(cfg_eos);
    }
    if (this->eos_token_ids.empty()) {
        const auto ids = this->tokenizer->encode(this->eos_token);
        if (!ids.empty()) this->eos_token_ids.push_back(ids.back());
    }
    if (this->eos_token_ids.empty()) {
        throw std::runtime_error("Failed to resolve eos_token_id for " + this->eos_token);
    }

    this->user_system_prompt = "";
    this->extra_context["user_system_prompt"] = this->user_system_prompt;
    this->_detect_chat_format(chat_template);
    this->tokenizer->is_doubled_encoded = true;   // byte-level BPE, like LFM2
}

std::string LFM3::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["enable_thinking"] = this->enable_think;
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message, opt);
}

bool LFM3::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->profiler_list[TKOEN_ENCODE_TIME].start();

    if (input.messages.empty() && input.prompt.empty() && input.images.empty() && input.audios.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }

    bool req_has_images = !input.images.empty();
    bool req_has_audios = !input.audios.empty();
    for (const auto& msg : input.messages) {
        if (msg.contains("images") && msg["images"].is_array() && !msg["images"].empty()) req_has_images = true;
        if (msg.contains("audios") && msg["audios"].is_array() && !msg["audios"].empty()) req_has_audios = true;
    }

    if (req_has_images && !this->has_vision_encoder) {
        throw ModelRequestError(400, false,
            "the loaded model does not support image input (no vision encoder weights)",
            "invalid_request_error");
    }
    if (req_has_audios && !this->has_audio_encoder) {
        throw ModelRequestError(400, false,
            "the loaded model does not support audio input (no audio encoder weights)",
            "invalid_request_error");
    }

    // Fast path: pure text request
    if (!req_has_images && !req_has_audios) {
        std::string templated_text;
        if (!input.messages.empty()) {
            templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
        } else {
            nlohmann::ordered_json messages;
            messages.push_back({ {"role", "user"}, {"content", input.prompt} });
            templated_text = this->apply_chat_template(messages);
        }

        std::vector<int> tokens = this->tokenizer->encode(templated_text);
        this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

        if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
            return this->_prefix_text_insert(meta_info, tokens, 0, "<|im_start|>user", is_cancelled,
                                             input.requested_max_new_tokens);
        }
        this->_prefix_legacy_path();
        return this->_shared_insert(meta_info, tokens, is_cancelled, nullptr, 0, input.requested_max_new_tokens);
    }

    // Multimodal path (images and/or audio clips)
    flm::lfm3::MultimodalPayload payload;
    payload.image_token_id = this->image_token_id;
    payload.audio_token_id = this->audio_token_id;

    std::vector<int> img_counts;
    std::vector<int> aud_counts;
    std::vector<uint64_t> img_hashes;
    std::vector<uint64_t> aud_hashes;
    flm::chat::ToolImageCacheKeys tool_keys;

    std::string templated_text;
    if (!input.messages.empty()) {
        if (!input.images.empty() || !input.audios.empty()) {
            throw ModelRequestError(400, false,
                "Cannot mix top-level images/audios with structured messages; attach media inside messages",
                "invalid_request_error");
        }
        nlohmann::ordered_json formatted = nlohmann::ordered_json::array();
        for (const auto& message : input.messages) {
            const bool msg_imgs = message.contains("images") && message["images"].is_array() && !message["images"].empty();
            const bool msg_auds = message.contains("audios") && message["audios"].is_array() && !message["audios"].empty();
            if (!msg_imgs && !msg_auds) {
                formatted.push_back(message);
                continue;
            }
            const bool tool_result = message.value("role", "") == "tool";
            const size_t first_img = payload.images.size();
            nlohmann::ordered_json parts = nlohmann::ordered_json::array();
            auto push_image = [&](const nlohmann::ordered_json& img_val) {
                if (!img_val.is_string()) {
                    throw ModelRequestError(400, false, "Unsupported non-string image entry", "invalid_request_error");
                }
                auto processed = this->preprocess_image_base64(img_val.get<std::string>());
                img_counts.push_back(processed.num_soft_tokens);
                img_hashes.push_back(hash_vision_image(processed));
                payload.images.push_back(std::move(processed));
                parts.push_back({{"type", "image"}});
            };
            auto push_audio = [&](const nlohmann::ordered_json& aud_val) {
                if (!aud_val.is_string()) {
                    throw ModelRequestError(400, false, "Unsupported non-string audio entry", "invalid_request_error");
                }
                auto processed = this->preprocess_audio_base64(aud_val.get<std::string>());
                aud_counts.push_back(processed.num_soft_tokens);
                aud_hashes.push_back(hash_audio_clip(processed));
                payload.audios.push_back(std::move(processed));
                parts.push_back({{"type", "audio"}});
            };
            if (tool_result && msg_imgs && message.contains("content") && message["content"].is_array()) {
                size_t img_idx = 0;
                const auto& imgs = message["images"];
                for (const auto& part : message["content"]) {
                    if (part.is_object() && part.value("type", "") == "image") {
                        if (img_idx >= imgs.size()) {
                            throw ModelRequestError(400, false, "Tool image placeholder count exceeds supplied images", "invalid_request_error");
                        }
                        push_image(imgs[img_idx++]);
                    } else {
                        parts.push_back(part);
                    }
                }
                while (img_idx < imgs.size()) {
                    push_image(imgs[img_idx++]);
                }
                if (msg_auds) {
                    for (const auto& aud_val : message["audios"]) {
                        push_audio(aud_val);
                    }
                }
            } else {
                if (msg_imgs) {
                    for (const auto& img_val : message["images"]) {
                        push_image(img_val);
                    }
                }
                if (msg_auds) {
                    for (const auto& aud_val : message["audios"]) {
                        push_audio(aud_val);
                    }
                }
                if (message.contains("content") && message["content"].is_string()) {
                    const std::string text = message["content"].get<std::string>();
                    if (!text.empty()) {
                        parts.push_back({{"type", "text"}, {"text", text}});
                    }
                }
            }
            if (tool_result) {
                tool_keys.record(message, first_img, payload.images.size());
            }
            nlohmann::ordered_json item = {
                {"role", message.value("role", "user")},
                {"content", std::move(parts)}
            };
            if (tool_result && message.contains("tool_call_id")) {
                item["tool_call_id"] = message["tool_call_id"];
            }
            if (message.contains("name")) {
                item["name"] = message["name"];
            }
            formatted.push_back(std::move(item));
        }
        templated_text = this->apply_chat_template(formatted, input.tools, meta_info.continue_final_message);
    } else {
        nlohmann::ordered_json parts = nlohmann::ordered_json::array();
        for (const auto& img_path : input.images) {
            auto processed = this->preprocess_image_file(img_path);
            img_counts.push_back(processed.num_soft_tokens);
            img_hashes.push_back(hash_vision_image(processed));
            payload.images.push_back(std::move(processed));
            parts.push_back({{"type", "image"}});
        }
        for (const auto& aud_path : input.audios) {
            auto processed = this->preprocess_audio_file(aud_path);
            aud_counts.push_back(processed.num_soft_tokens);
            aud_hashes.push_back(hash_audio_clip(processed));
            payload.audios.push_back(std::move(processed));
            parts.push_back({{"type", "audio"}});
        }
        if (!input.prompt.empty()) {
            parts.push_back({{"type", "text"}, {"text", input.prompt}});
        }
        nlohmann::ordered_json messages = nlohmann::ordered_json::array();
        messages.push_back({{"role", "user"}, {"content", parts}});
        templated_text = this->apply_chat_template(messages);
    }

    const std::vector<int> raw_tokens = this->tokenizer->encode(templated_text);
    std::vector<int> tokens;
    try {
        tokens = flm::lfm3::lfm3_expand_media_tokens(
            raw_tokens, this->image_token_id, img_counts, this->audio_token_id, aud_counts);
    } catch (const std::exception& e) {
        throw ModelRequestError(400, false, e.what(), "invalid_request_error");
    }
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    // Content-hashed media spans for prefix reuse across multi-turn multimodal conversations.
    for (size_t i = 0; i < img_hashes.size(); ++i) {
        img_hashes[i] = tool_keys.bind(i, img_hashes[i]);
    }
    std::vector<prompt_media_t> media;
    if (!img_counts.empty()) {
        std::vector<size_t> img_counts_sz(img_counts.begin(), img_counts.end());
        std::vector<prompt_media_t> img_media;
        prompt_media_from_counts(tokens, this->image_token_id, img_counts_sz, prompt_media_t::kImage, img_media);
        for (size_t i = 0; i < img_media.size() && i < img_hashes.size(); ++i) {
            img_media[i].hash = img_hashes[i];
        }
        media.insert(media.end(), img_media.begin(), img_media.end());
    }
    if (!aud_counts.empty()) {
        std::vector<size_t> aud_counts_sz(aud_counts.begin(), aud_counts.end());
        std::vector<prompt_media_t> aud_media;
        prompt_media_from_counts(tokens, this->audio_token_id, aud_counts_sz, prompt_media_t::kAudio, aud_media);
        for (size_t i = 0; i < aud_media.size() && i < aud_hashes.size(); ++i) {
            aud_media[i].hash = aud_hashes[i];
        }
        media.insert(media.end(), aud_media.begin(), aud_media.end());
    }
    std::sort(media.begin(), media.end(), [](const prompt_media_t& a, const prompt_media_t& b) {
        return a.begin < b.begin;
    });

    const bool slot_mode = this->_prefix_slot_mode(meta_info, tokens.size(), 0);
    size_t match_len = 0;
    std::vector<int> full_tokens;
    std::vector<uint64_t> media_hashes;
    if (slot_mode) {
        full_tokens = tokens;
        media_hashes = prefix_media_run_hashes(
            tokens, media,
            this->has_vision_encoder ? this->image_token_id : -1,
            this->has_audio_encoder ? this->audio_token_id : -1);
        match_len = this->_prefix_resume(this->prefix_cache_, full_tokens, media_hashes);
    } else {
        this->_prefix_legacy_path();
    }

    const prompt_reuse_t plan = this->_plan_reuse(tokens, media);
    if (plan.clear) {
        match_len = 0;
    }
    const size_t drop_imgs = plan.skipped_media[prompt_media_t::kImage];
    if (drop_imgs > 0) {
        const size_t n_drop = std::min(drop_imgs, payload.images.size());
        payload.images.erase(payload.images.begin(), payload.images.begin() + static_cast<std::ptrdiff_t>(n_drop));
    }
    const size_t drop_auds = plan.skipped_media[prompt_media_t::kAudio];
    if (drop_auds > 0) {
        const size_t n_drop = std::min(drop_auds, payload.audios.size());
        payload.audios.erase(payload.audios.begin(), payload.audios.begin() + static_cast<std::ptrdiff_t>(n_drop));
    }

    const bool has_remaining = !payload.images.empty() || !payload.audios.empty();
    const int first_len_run = has_remaining ? static_cast<int>(plan.media_end) : 0;
    if (slot_mode) {
        return this->_prefix_insert(this->prefix_cache_, meta_info, tokens, full_tokens, media_hashes, match_len,
                                    "<|im_start|>user",
                                    has_remaining ? static_cast<void*>(&payload) : nullptr,
                                    first_len_run, is_cancelled, input.requested_max_new_tokens);
    }
    return this->_shared_insert(meta_info, tokens, is_cancelled,
                                has_remaining ? static_cast<void*>(&payload) : nullptr,
                                first_len_run, input.requested_max_new_tokens);
}

std::string LFM3::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    auto* engine = dynamic_cast<lfm3_npu*>(this->lm_engine);
    const char* disabled = std::getenv("FLM_DISABLE_SPECULATION");
    // The streaming logprob aligner expects one sample to be recorded at a time.
    if (engine && engine->supports_speculation() && meta_info.logprobs_top_n < 0 &&
        (!disabled || std::strcmp(disabled, "1") != 0)) {
        return this->_speculative_generate(*engine, meta_info, length_limit, os, std::move(is_cancelled));
    }
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
}

std::string LFM3::_speculative_generate(lfm3_npu& engine, chat_meta_info_t& meta_info, int length_limit,
                                       std::ostream& os, std::function<bool()> is_cancelled) {
    const bool greedy = this->sampler->top_k == 1;
    const bool penalties = !this->sampler->penalties_paused && this->sampler->repeat_last_n != 0 &&
        (this->sampler->rep_penalty != 1.0f || this->sampler->freq_penalty != 0.0f || this->sampler->pre_penalty != 0.0f);
    const auto stops = meta_info.ignore_eos ? std::span<const int>{} : std::span<const int>(this->eos_token_ids);
    auto sample = [&](int row, buffer<bf16>& logits) {
        this->profiler_list[SAMPLING_TIME].start();
        const int token = this->_sample(logits, meta_info, row);
        this->profiler_list[SAMPLING_TIME].stop(1);
        return token;
    };
    return this->_shared_generate(meta_info, length_limit, os, std::move(is_cancelled), [&](int anchor, int budget) {
        // thinking off (reasoning_closed) needs the sampler too: it keeps <think> out
        if (!greedy || penalties || meta_info.constraint || this->_eos_masked(meta_info, 0) ||
            meta_info.reasoning_closed)
            return engine.speculate(anchor, budget, stops, sample);
        auto tokens = engine.speculate(anchor, budget, stops);
        if (!tokens.empty()) {
            meta_info.insert_sample_pending = false;
            for (int token : tokens) this->sampler->ring_buffer_update_sparse(token);
        }
        return tokens;
    });
}

std::string LFM3::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
