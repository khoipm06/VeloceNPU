/// \file modeling_lfm3.hpp
/// \brief LFM3 class (text, LFM3-VL, LFM3-Audio, and LFM3-Omni frontends).
/// \note LiquidAI LFM3 (conv + sliding-window + full attention), ChatML template with a thinking switch,
///       plus native vision (`Lfm3VlVisionModel`) and audio (`Lfm3OmniEncoder`) preprocessing.

#pragma once
#include "AutoModel/automodel.hpp"
#include "audio/audio_reader.hpp"
#include "image/image_reader.hpp"
#include "models/lfm3/lfm3_multimodal_payload.hpp"

#include <vector>

class lfm3_npu;

/************              LFM3 family            **************/
class LFM3 : public AutoModel {
private:
    /// the template opens a reasoning block (`<think>`) by default; turning it off renders `<think></think>`
    bool enable_think = true;

    // Multimodal capabilities and token IDs detected from config.json / processor_config.json
    bool has_vision_encoder = false;
    bool has_audio_encoder = false;
    int image_token_id = 125030;
    int audio_token_id = 125031;

    // Vision preprocessing configuration (Lfm3VlImageProcessor defaults)
    int vision_patch_size = 16;
    int vision_temporal_patch_size = 2;
    int vision_merge_size = 2;
    int vision_shortest_edge = 65536;
    int vision_longest_edge = 1048576;  // capped at 1024x1024 (1024 soft tokens) to stay within default context budgets
    float vision_rescale_factor = 1.0f / 255.0f;
    float vision_image_mean = 0.5f;
    float vision_image_std = 0.5f;
    int image_pre_resize = 0;

    // Audio preprocessing configuration (Lfm3OmniFeatureExtractor defaults)
    int audio_sample_rate = 16000;
    int audio_n_mels = 128;
    int audio_n_fft = 400;
    int audio_hop_length = 160;
    int audio_win_length = 400;
    float audio_log_floor = -12.0f;
    float audio_norm_offset = 4.0f;
    float audio_norm_divisor = 4.0f;
    int audio_encoder_stride = 8;
    std::vector<float> audio_window_;
    std::vector<float> audio_mel_filters_;

    ImageReader image_reader_;
    AudioReader audio_reader_;

    struct CachedVisionEntry {
        uint64_t key_hash = 0;
        std::string key_b64;
        flm::lfm3::VisionImageInput value;
    };
    struct CachedAudioEntry {
        uint64_t key_hash = 0;
        std::string key_b64;
        flm::lfm3::AudioClipInput value;
    };
    std::vector<CachedVisionEntry> vision_b64_cache_;
    std::vector<CachedAudioEntry> audio_b64_cache_;

    void setup_tokenizer(std::string model_path);
    void configure_multimodal(const json& model_info);

    flm::lfm3::VisionImageInput preprocess_image_decoded(image_data_t& decoded);
    flm::lfm3::VisionImageInput preprocess_image_file(const std::string& filename);
    flm::lfm3::VisionImageInput preprocess_image_base64(const std::string& base64_str);
    flm::lfm3::AudioClipInput preprocess_audio_pcm(const audio_data_t& audio);
    flm::lfm3::AudioClipInput preprocess_audio_file(const std::string& filename);
    flm::lfm3::AudioClipInput preprocess_audio_base64(const std::string& base64_str);
    std::string _speculative_generate(lfm3_npu& engine, chat_meta_info_t& meta_info, int length_limit,
                                      std::ostream& os, std::function<bool()> is_cancelled);

public:
    LFM3(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool thinking_enabled() const override {
        return this->enable_think;
    }
    bool supports_continue_final_message() const override {
        return true;
    }

    /// \brief enable_think / toggle_think / reasoning_effort / img_pre_resize and everything the base class handles
    bool configure_parameter(std::string parameter_name, const std::any& value) override {
        if (parameter_name == "enable_think") {
            try {
                this->enable_think = std::any_cast<bool>(value);
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "reasoning_effort") {
            try {
                const std::string effort = std::any_cast<std::string>(value);
                if (effort == "high" || effort == "medium" || effort == "low")
                    this->enable_think = true;
                else if (effort == "none")
                    this->enable_think = false;
                else
                    header_print("WARNING", "Reasoning effort must be 'none', 'low', 'medium' or 'high'!");
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "toggle_think") {
            this->enable_think = !this->enable_think;
            return true;
        }
        else if (parameter_name == "img_pre_resize") {
            try {
                const int next_resize = std::any_cast<int>(value);
                if (next_resize != this->image_pre_resize) {
                    this->image_pre_resize = next_resize;
                    this->vision_b64_cache_.clear();
                }
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        return AutoModel::configure_parameter(parameter_name, value);
    }
};
