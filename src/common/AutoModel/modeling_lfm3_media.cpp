/// \file modeling_lfm3_media.cpp
/// \brief Vision and audio preprocessing for LFM3-VL, LFM3-Audio, and LFM3-Omni.

#include "AutoModel/modeling_lfm3.hpp"
#include "audio_process_utils/audioproc.hpp"
#include "image_process_utils/imageproc.hpp"
#include "models/lfm3/lfm3_media_preprocess.hpp"
#include "prefix_slot_cache.hpp"
#include "base64.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {

int pre_resize_max_height(int mode) {
    switch (mode) {
        case 1: return 480;
        case 2: return 720;
        case 3: return 1080;
        case 4: return 1440;
        case 5: return 2160;
        case 6: return 2880;
        case 7: return 3240;
        case 8: return 4320;
        default: return 0;
    }
}

}  // namespace

flm::lfm3::VisionImageInput LFM3::preprocess_image_decoded(image_data_t& decoded) {
    if (decoded.width <= 0 || decoded.height <= 0 || decoded.pixels.size() == 0) {
        image_reader_.recycle(decoded);
        throw ModelRequestError(400, false, "Failed to decode image input", "invalid_request_error");
    }

    const int max_h = pre_resize_max_height(this->image_pre_resize);
    if (max_h > 0 && decoded.height > max_h) {
        image_data_t pre_resized;
        const float ratio = static_cast<float>(max_h) / static_cast<float>(decoded.height);
        const int target_w = std::max(1, static_cast<int>(static_cast<float>(decoded.width) * ratio));
        if (image_reader_.resize_image(decoded, target_w, max_h, pre_resized)) {
            image_reader_.recycle(decoded);
            decoded = std::move(pre_resized);
        }
    }

    image_data_t chw;
    if (!image_reader_.reorder_hwc_to_chw(decoded, chw)) {
        image_reader_.recycle(decoded);
        throw ModelRequestError(400, false, "Failed to convert image from HWC to CHW", "invalid_request_error");
    }
    image_reader_.recycle(decoded);

    const int factor = this->vision_patch_size * this->vision_merge_size;
    std::pair<int, int> hw;
    try {
        hw = flm::lfm3::lfm3_smart_resize(chw.height, chw.width, factor,
                                          this->vision_shortest_edge, this->vision_longest_edge);
    } catch (const std::exception& e) {
        image_reader_.recycle(chw);
        throw ModelRequestError(400, false, std::string("Invalid image dimensions: ") + e.what(), "invalid_request_error");
    }
    const int resized_h = hw.first;
    const int resized_w = hw.second;

    std::vector<uint8_t> resized = imgproc::resize_bicubic_antialias_rgb_planar_optimized(
        chw.pixels.data(), chw.width, chw.height, resized_w, resized_h, /*antialias=*/true);
    image_reader_.recycle(chw);

    std::vector<float> norm_chw(static_cast<size_t>(3) * static_cast<size_t>(resized_h) * static_cast<size_t>(resized_w));
    imgproc::rescale_and_normalize_optimized(
        resized.data(), norm_chw.data(), resized_w, resized_h, 3,
        /*do_rescale=*/true, this->vision_rescale_factor,
        /*do_normalize=*/true, this->vision_image_mean, this->vision_image_std);

    flm::lfm3::VisionImageInput out;
    flm::lfm3::lfm3_patchify_chw(
        norm_chw.data(), resized_h, resized_w,
        this->vision_patch_size, this->vision_merge_size, this->vision_temporal_patch_size,
        out.patches, out.grid_h, out.grid_w, out.num_soft_tokens);
    return out;
}

flm::lfm3::VisionImageInput LFM3::preprocess_image_file(const std::string& filename) {
    image_data_t decoded;
    if (!image_reader_.load_image(filename, decoded)) {
        throw ModelRequestError(400, false, "Failed to load image file: " + filename, "invalid_request_error");
    }
    return preprocess_image_decoded(decoded);
}

flm::lfm3::VisionImageInput LFM3::preprocess_image_base64(const std::string& base64_str) {
    constexpr size_t kMaxVisionCacheEntries = 4;
    constexpr size_t kMaxVisionCacheBytes = 64ull * 1024ull * 1024ull;
    const uint64_t key_hash = prefix_hash_bytes(base64_str.data(), base64_str.size(), 0xcbf29ce484222325ull);
    for (size_t i = 0; i < this->vision_b64_cache_.size(); ++i) {
        if (this->vision_b64_cache_[i].key_hash == key_hash &&
            this->vision_b64_cache_[i].key_b64 == base64_str) {
            if (i + 1 < this->vision_b64_cache_.size()) {
                CachedVisionEntry hit = std::move(this->vision_b64_cache_[i]);
                this->vision_b64_cache_.erase(this->vision_b64_cache_.begin() + static_cast<std::ptrdiff_t>(i));
                this->vision_b64_cache_.push_back(std::move(hit));
            }
            return this->vision_b64_cache_.back().value;
        }
    }

    image_data_t decoded;
    if (!image_reader_.load_image_base64(base64_str, decoded)) {
        throw ModelRequestError(400, false, "Failed to decode base64 image payload", "invalid_request_error");
    }
    auto out = preprocess_image_decoded(decoded);

    const size_t entry_bytes = base64_str.size() + out.patches.size() * sizeof(uint16_t);
    if (entry_bytes <= kMaxVisionCacheBytes / 2) {
        auto total_bytes = [&]() {
            size_t sum = entry_bytes;
            for (const auto& e : this->vision_b64_cache_) {
                sum += e.key_b64.size() + e.value.patches.size() * sizeof(uint16_t);
            }
            return sum;
        };
        while (!this->vision_b64_cache_.empty() &&
               (this->vision_b64_cache_.size() >= kMaxVisionCacheEntries || total_bytes() > kMaxVisionCacheBytes)) {
            this->vision_b64_cache_.erase(this->vision_b64_cache_.begin());
        }
        this->vision_b64_cache_.push_back(CachedVisionEntry{key_hash, base64_str, out});
    }
    return out;
}

flm::lfm3::AudioClipInput LFM3::preprocess_audio_pcm(const audio_data_t& audio) {
    if (audio.samples.empty() || audio.channels <= 0) {
        throw ModelRequestError(400, false, "Empty or invalid audio input", "invalid_request_error");
    }
    if (audio.channels != 1) {
        throw ModelRequestError(400, false, "Expected mono audio after downmix", "invalid_request_error");
    }

    if (audio.samples.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw ModelRequestError(400, false, "Audio input exceeds maximum supported sample count", "invalid_request_error");
    }
    const int n_samples = static_cast<int>(audio.samples.size());
    const int padded_len = flm::lfm3::lfm3_audio_pad_length(n_samples, this->audio_n_fft, this->audio_hop_length);
    const int num_frames = flm::lfm3::lfm3_audio_num_frames(n_samples, this->audio_n_fft, this->audio_hop_length);
    const int n_freq = this->audio_n_fft / 2 + 1;

    std::vector<float> padded(static_cast<size_t>(padded_len), 0.0f);
    std::copy(audio.samples.begin(), audio.samples.end(), padded.begin());

    if (this->audio_window_.size() != static_cast<size_t>(this->audio_n_fft)) {
        this->audio_window_ = audioproc::window_function_optimized(
            this->audio_win_length, "hann", /*periodic=*/true, this->audio_n_fft, /*center=*/true);
    }
    if (this->audio_mel_filters_.size() != static_cast<size_t>(n_freq) * static_cast<size_t>(this->audio_n_mels)) {
        this->audio_mel_filters_ = audioproc::mel_filter_bank_optimized(
            n_freq, this->audio_n_mels, 0.0f,
            static_cast<float>(this->audio_sample_rate) * 0.5f,
            this->audio_sample_rate,
            /*apply_slaney_norm=*/true,
            /*slaney_mel_scale=*/true);
    }

    std::vector<float> power(static_cast<size_t>(num_frames) * static_cast<size_t>(n_freq));
    const int got_frames = audioproc::stft_power_optimized(
        padded.data(), padded_len, this->audio_window_.data(),
        this->audio_n_fft, this->audio_hop_length,
        /*center=*/false, audioproc::StftPadMode::constant,
        power.data());
    if (got_frames != num_frames) {
        throw std::runtime_error("lfm3_audio: STFT frame count mismatch (" +
                                 std::to_string(got_frames) + " != " + std::to_string(num_frames) + ")");
    }

    std::vector<float> mel_t_major(static_cast<size_t>(num_frames) * static_cast<size_t>(this->audio_n_mels));
    audioproc::mel_spectrogram_optimized(
        power.data(), this->audio_mel_filters_.data(), mel_t_major.data(),
        num_frames, n_freq, this->audio_n_mels);

    flm::lfm3::AudioClipInput out;
    out.num_mel_bins = this->audio_n_mels;
    out.num_frames = num_frames;
    out.num_soft_tokens = flm::lfm3::lfm3_audio_num_tokens(num_frames, this->audio_encoder_stride);
    flm::lfm3::lfm3_finalize_log_mel_transposed(
        mel_t_major.data(), num_frames, this->audio_n_mels,
        this->audio_log_floor, this->audio_norm_offset, this->audio_norm_divisor,
        out.mel_features);
    return out;
}

flm::lfm3::AudioClipInput LFM3::preprocess_audio_file(const std::string& filename) {
    audio_data_t audio;
    if (!audio_reader_.load_audio(filename, audio, this->audio_sample_rate, MonoDownmixMode::MEAN)) {
        throw ModelRequestError(400, false, "Failed to load audio file: " + filename, "invalid_request_error");
    }
    return preprocess_audio_pcm(audio);
}

flm::lfm3::AudioClipInput LFM3::preprocess_audio_base64(const std::string& base64_str) {
    constexpr size_t kMaxAudioCacheEntries = 8;
    constexpr size_t kMaxAudioCacheBytes = 16ull * 1024ull * 1024ull;
    const uint64_t key_hash = prefix_hash_bytes(base64_str.data(), base64_str.size(), 0x84222325cbf29ce4ull);
    for (size_t i = 0; i < this->audio_b64_cache_.size(); ++i) {
        if (this->audio_b64_cache_[i].key_hash == key_hash &&
            this->audio_b64_cache_[i].key_b64 == base64_str) {
            if (i + 1 < this->audio_b64_cache_.size()) {
                CachedAudioEntry hit = std::move(this->audio_b64_cache_[i]);
                this->audio_b64_cache_.erase(this->audio_b64_cache_.begin() + static_cast<std::ptrdiff_t>(i));
                this->audio_b64_cache_.push_back(std::move(hit));
            }
            return this->audio_b64_cache_.back().value;
        }
    }

    std::string payload = base64_str;
    if (payload.size() >= 5 &&
        (payload[0] == 'd' || payload[0] == 'D') &&
        (payload[1] == 'a' || payload[1] == 'A') &&
        (payload[2] == 't' || payload[2] == 'T') &&
        (payload[3] == 'a' || payload[3] == 'A') &&
        payload[4] == ':') {
        const size_t comma = payload.find(',');
        if (comma == std::string::npos) {
            throw ModelRequestError(400, false, "Malformed audio data URL: missing ',' separator", "invalid_request_error");
        }
        std::string hdr = payload.substr(5, comma - 5);
        std::transform(hdr.begin(), hdr.end(), hdr.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        const std::string media_type = hdr.substr(0, hdr.find(';'));
        if (media_type.rfind("audio/", 0) != 0) {
            throw ModelRequestError(400, false, "Audio data URL media type '" + media_type + "' is not audio/*", "invalid_request_error");
        }
        if (hdr.size() < 7 || hdr.compare(hdr.size() - 7, 7, ";base64") != 0) {
            throw ModelRequestError(400, false, "Audio data URL must be base64-encoded (data:audio/...;base64,...)", "invalid_request_error");
        }
        payload = payload.substr(comma + 1);
    }

    if (payload.empty()) {
        throw ModelRequestError(400, false, "Empty base64 audio payload", "invalid_request_error");
    }

    std::string raw;
    try {
        raw = base64::from_base64(payload);
    } catch (const std::exception&) {
        throw ModelRequestError(400, false, "Audio payload is not valid base64", "invalid_request_error");
    }
    if (raw.empty()) {
        throw ModelRequestError(400, false, "Empty base64 audio payload", "invalid_request_error");
    }
    audio_data_t audio;
    if (!audio_reader_.load_audio_from_memory(
            reinterpret_cast<const uint8_t*>(raw.data()), raw.size(),
            audio, this->audio_sample_rate, MonoDownmixMode::MEAN)) {
        throw ModelRequestError(400, false, "Failed to decode base64 audio payload", "invalid_request_error");
    }
    auto out = preprocess_audio_pcm(audio);
    const size_t entry_bytes = base64_str.size() + out.mel_features.size() * sizeof(float);
    if (entry_bytes <= kMaxAudioCacheBytes / 2) {
        auto total_bytes = [&]() {
            size_t sum = entry_bytes;
            for (const auto& e : this->audio_b64_cache_) {
                sum += e.key_b64.size() + e.value.mel_features.size() * sizeof(float);
            }
            return sum;
        };
        while (!this->audio_b64_cache_.empty() &&
               (this->audio_b64_cache_.size() >= kMaxAudioCacheEntries || total_bytes() > kMaxAudioCacheBytes)) {
            this->audio_b64_cache_.erase(this->audio_b64_cache_.begin());
        }
        this->audio_b64_cache_.push_back(CachedAudioEntry{key_hash, base64_str, out});
    }
    return out;
}
