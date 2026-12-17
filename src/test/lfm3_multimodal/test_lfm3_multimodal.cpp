/// \file test_lfm3_multimodal.cpp
/// \brief CPU unit tests for LFM3 multimodal Q4NX conversion, schema normalization,
///        quantization round-trip fidelity, and atomic packaging.

#include "models/lfm3/lfm3_q4nx_convert.hpp"
#include "chat/tool_images.hpp"
#include "input_audio_extract.hpp"
#include "models/lfm3/lfm3_media_preprocess.hpp"
#include "modules/aie2_q4nx_host.hpp"
#include "lfm3_vision.hpp"
#include "lfm3_audio.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::cerr << "FAIL (" << __FILE__ << ":" << __LINE__ << "): " << #cond << "\n"; \
        std::exit(1); \
    } \
} while (0)

struct SynthTensor {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape;
    std::vector<uint8_t> bytes;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<SynthTensor>& tensors) {
    nlohmann::json hdr;
    uint64_t off = 0;
    for (const auto& t : tensors) {
        hdr[t.name] = {
            {"dtype", t.dtype},
            {"shape", t.shape},
            {"data_offsets", {off, off + t.bytes.size()}},
        };
        off += t.bytes.size();
    }
    const std::string hdr_str = hdr.dump();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
    out.flush();
    REQUIRE(out.good());
}

nlohmann::json read_q4nx_header(const std::filesystem::path& path, uint64_t& data_base) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.is_open());
    uint64_t hdr_len = 0;
    in.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
    REQUIRE(in.good());
    std::string s(static_cast<size_t>(hdr_len), '\0');
    in.read(s.data(), static_cast<std::streamsize>(hdr_len));
    REQUIRE(in.good());
    data_base = 8ull + hdr_len;
    return nlohmann::json::parse(s);
}

std::vector<uint8_t> read_q4nx_tensor(const std::filesystem::path& path, const nlohmann::json& hdr,
                                      uint64_t data_base, const std::string& name) {
    REQUIRE(hdr.contains(name));
    const auto offs = hdr.at(name).at("data_offsets").get<std::vector<uint64_t>>();
    const size_t nbytes = static_cast<size_t>(offs[1] - offs[0]);
    std::vector<uint8_t> buf(nbytes);
    std::ifstream in(path, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(data_base + offs[0]), std::ios::beg);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(nbytes));
    REQUIRE(in.good());
    return buf;
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na * nb) + 1e-30);
}

void test_q4nx_quantize_dequant_roundtrip() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    const int rows = 64;
    const int cols = 512;
    std::vector<float> src(static_cast<size_t>(rows) * cols);
    for (float& v : src) v = dist(rng);

    for (bool is_signed : {true, false}) {
        std::vector<uint8_t> qbytes;
        flm::lfm3::quantize_matrix_q4nx(src.data(), rows, cols, is_signed, qbytes);

        flm::q4nx::qmat m;
        m.base = qbytes.data();
        m.rows = rows;
        m.cols = cols;
        m.is_signed = is_signed;
        m.vblocks = 1;
        REQUIRE(qbytes.size() == m.bytes());
        REQUIRE(flm::q4nx::detect_q4_signed(m, !is_signed) == is_signed);

        // Dequantize via flm::q4nx::dequant_block_row and compare against FP32 source.
        std::vector<float> recon(static_cast<size_t>(rows) * cols);
        std::vector<float> blk_row(static_cast<size_t>(cols) * flm::q4nx::QB_ROWS);
        for (int rb = 0; rb < rows / flm::q4nx::QB_ROWS; ++rb) {
            flm::q4nx::dequant_block_row(blk_row.data(), m, rb);
            for (int r = 0; r < flm::q4nx::QB_ROWS; ++r) {
                for (int c = 0; c < cols; ++c) {
                    recon[static_cast<size_t>(rb * flm::q4nx::QB_ROWS + r) * cols + c] =
                        blk_row[static_cast<size_t>(c) * flm::q4nx::QB_ROWS + r];
                }
            }
        }
        const double cos_w = cosine_sim(src.data(), recon.data(), src.size());
        std::cout << "  roundtrip " << (is_signed ? "Q4_0" : "Q4_1") << " weight cosine=" << cos_w << "\n";
        REQUIRE(cos_w >= 0.994);

        // Verify matmul accuracy against FP32 reference on random BF16 inputs.
        const int L = 4;
        std::vector<uint16_t> x_bf(static_cast<size_t>(L) * cols);
        std::vector<float> x_f(static_cast<size_t>(L) * cols);
        for (size_t i = 0; i < x_f.size(); ++i) {
            x_bf[i] = flm::q4nx::f2bf(dist(rng));
            x_f[i] = flm::q4nx::bf2f(x_bf[i]);
        }
        std::vector<uint16_t> y_bf(static_cast<size_t>(L) * rows);
        flm::q4nx::matmul(y_bf.data(), rows, m, x_bf.data(), cols, L);

        std::vector<float> y_got(static_cast<size_t>(L) * rows);
        std::vector<float> y_ref(static_cast<size_t>(L) * rows, 0.0f);
        for (int l = 0; l < L; ++l) {
            for (int r = 0; r < rows; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < cols; ++c) {
                    acc += x_f[static_cast<size_t>(l) * cols + c] * src[static_cast<size_t>(r) * cols + c];
                }
                y_ref[static_cast<size_t>(l) * rows + r] = acc;
                y_got[static_cast<size_t>(l) * rows + r] = flm::q4nx::bf2f(y_bf[static_cast<size_t>(l) * rows + r]);
            }
        }
        const double cos_y = cosine_sim(y_ref.data(), y_got.data(), y_ref.size());
        std::cout << "  roundtrip " << (is_signed ? "Q4_0" : "Q4_1") << " matmul cosine=" << cos_y << "\n";
        REQUIRE(cos_y >= 0.994);
    }
}

SynthTensor make_bf16_tensor(const std::string& name, std::vector<size_t> shape, std::mt19937& rng) {
    size_t n = 1;
    for (size_t d : shape) n *= d;
    std::normal_distribution<float> dist(0.0f, 0.2f);
    SynthTensor t;
    t.name = name;
    t.dtype = "BF16";
    t.shape = std::move(shape);
    t.bytes.resize(n * 2);
    uint16_t* p = reinterpret_cast<uint16_t*>(t.bytes.data());
    for (size_t i = 0; i < n; ++i) p[i] = flm::lfm3::q4nx_f2bf(dist(rng));
    return t;
}

void test_omni_and_audio_schema_conversion() {
    std::mt19937 rng(123);
    const auto tmp_dir = std::filesystem::temp_directory_path() / "veloce_test_lfm3_conv";
    std::filesystem::create_directories(tmp_dir);

    // 1. Synthetic Omni checkpoint (VL + Audio + Language + DepthDecoder to skip).
    const auto omni_in = tmp_dir / "omni.safetensors";
    const auto omni_out = tmp_dir / "omni.q4nx";
    std::vector<SynthTensor> omni_tensors = {
        make_bf16_tensor("model.language_model.embed_tokens.weight", {32, 256}, rng),
        make_bf16_tensor("model.language_model.embedding_norm.weight", {256}, rng),
        make_bf16_tensor("model.language_model.layers.0.conv.in_proj.weight", {96, 256}, rng),
        make_bf16_tensor("model.language_model.layers.0.conv.conv.weight", {256, 1, 7}, rng),
        make_bf16_tensor("model.language_model.layers.0.operator_norm.weight", {256}, rng),
        make_bf16_tensor("model.vision_tower.patchifier.weight", {64, 256}, rng),
        make_bf16_tensor("model.vision_tower.embedding_norm.weight", {64}, rng),
        make_bf16_tensor("model.vision_tower.layers.0.conv.in_proj.weight", {96, 256}, rng),
        make_bf16_tensor("model.vision_tower.layers.0.conv.spatial_conv.weight", {64, 1, 3, 3}, rng),
        make_bf16_tensor("model.multi_modal_projector.layer_norm.weight", {64}, rng),
        make_bf16_tensor("model.multi_modal_projector.layer_norm.bias", {64}, rng),
        make_bf16_tensor("model.multi_modal_projector.linear_1.weight", {64, 256}, rng),
        make_bf16_tensor("model.multi_modal_projector.linear_1.bias", {64}, rng),
        make_bf16_tensor("model.audio_encoder.downsample.conv_in.weight", {16, 1, 3, 3}, rng),
        make_bf16_tensor("model.audio_encoder.downsample.conv_in.bias", {16}, rng),
        make_bf16_tensor("model.audio_encoder.lfm.embedding_norm.weight", {256}, rng),
        make_bf16_tensor("model.audio_encoder.lfm.layers.0.self_attn.q_proj.weight", {32, 256}, rng),
        make_bf16_tensor("model.audio_projector.layer_norm.weight", {256}, rng),
        make_bf16_tensor("model.audio_projector.linear_1.weight", {64, 256}, rng),
        make_bf16_tensor("model.audio_projector.linear_1.bias", {64}, rng),
        make_bf16_tensor("model.depth_decoder.mask_embedding", {64}, rng),
        make_bf16_tensor("model.codebook_embedding.weight", {64, 256}, rng),
    };
    write_safetensors(omni_in, omni_tensors);

    const auto st = flm::lfm3::convert_safetensors_to_q4nx(omni_in.string(), omni_out.string());
    REQUIRE(st.has_vision);
    REQUIRE(st.has_audio);
    REQUIRE(st.skipped_tensors == 2);
    REQUIRE(st.q4_1_tensors == 1); // synthesized tied lm_head.weight
    REQUIRE(st.q4_0_tensors == 5); // lm conv.in_proj, vis conv.in_proj, vp linear_1, aud q_proj, ap linear_1

    uint64_t data_base = 0;
    const auto hdr = read_q4nx_header(omni_out, data_base);
    REQUIRE(hdr.contains("model.token_embd.weight") && hdr.at("model.token_embd.weight").at("dtype") == "BF16");
    REQUIRE(hdr.contains("lm_head.weight") && hdr.at("lm_head.weight").at("dtype") == "Q4NX");
    REQUIRE(hdr.contains("model.layers.0.conv.in_proj.weight") && hdr.at("model.layers.0.conv.in_proj.weight").at("dtype") == "Q4NX");
    REQUIRE(hdr.contains("vision_tower.patchifier.weight") && hdr.at("vision_tower.patchifier.weight").at("dtype") == "BF16");
    REQUIRE(hdr.contains("vision_tower.layers.0.conv.in_proj.weight") && hdr.at("vision_tower.layers.0.conv.in_proj.weight").at("dtype") == "Q4NX");
    REQUIRE(hdr.contains("multi_modal_projector.linear_1.weight") && hdr.at("multi_modal_projector.linear_1.weight").at("dtype") == "Q4NX");
    REQUIRE(hdr.contains("audio_encoder.downsample.conv_in.weight") && hdr.at("audio_encoder.downsample.conv_in.weight").at("dtype") == "BF16");
    REQUIRE(hdr.contains("audio_encoder.lfm.layers.0.self_attn.q_proj.weight") && hdr.at("audio_encoder.lfm.layers.0.self_attn.q_proj.weight").at("dtype") == "Q4NX");
    REQUIRE(hdr.contains("audio_projector.linear_1.weight") && hdr.at("audio_projector.linear_1.weight").at("dtype") == "Q4NX");
    REQUIRE(!hdr.contains("model.depth_decoder.mask_embedding"));

    // Verify tied lm_head.weight is Q4_1 unsigned and matches embed_tokens.weight.
    const auto lm_bytes = read_q4nx_tensor(omni_out, hdr, data_base, "lm_head.weight");
    const auto emb_bytes = read_q4nx_tensor(omni_out, hdr, data_base, "model.token_embd.weight");
    flm::q4nx::qmat lm_m;
    lm_m.base = lm_bytes.data();
    lm_m.rows = 32;
    lm_m.cols = 256;
    lm_m.is_signed = false;
    lm_m.vblocks = 1;
    REQUIRE(!flm::q4nx::detect_q4_signed(lm_m, true));
    std::vector<float> blk(256 * 32), recon(32 * 256), ref(32 * 256);
    flm::q4nx::dequant_block_row(blk.data(), lm_m, 0);
    const uint16_t* emb_u16 = reinterpret_cast<const uint16_t*>(emb_bytes.data());
    for (int r = 0; r < 32; ++r) {
        for (int c = 0; c < 256; ++c) {
            recon[static_cast<size_t>(r) * 256 + c] = blk[static_cast<size_t>(c) * 32 + r];
            ref[static_cast<size_t>(r) * 256 + c] = flm::q4nx::bf2f(emb_u16[static_cast<size_t>(r) * 256 + c]);
        }
    }
    REQUIRE(cosine_sim(ref.data(), recon.data(), ref.size()) >= 0.995);

    // 2. Legacy LFM3-Audio-2B naming (lfm.model.*, encoder.downsample.*, encoder.lfm.lfm.*, mlp.model.{0,1,3}.*).
    const auto aud_dir = tmp_dir / "audio_model";
    std::filesystem::create_directories(aud_dir);
    std::vector<SynthTensor> aud_tensors = {
        make_bf16_tensor("lfm.model.embed_tokens.weight", {32, 256}, rng),
        make_bf16_tensor("lfm.model.embedding_norm.weight", {256}, rng),
        make_bf16_tensor("encoder.downsample.conv_in.weight", {16, 1, 3, 3}, rng),
        make_bf16_tensor("encoder.lfm.lfm.embedding_norm.weight", {256}, rng),
        make_bf16_tensor("encoder.lfm.lfm.layers.0.conv.in_proj.weight", {96, 256}, rng),
        make_bf16_tensor("mlp.model.0.weight", {256}, rng),
        make_bf16_tensor("mlp.model.0.bias", {256}, rng),
        make_bf16_tensor("mlp.model.1.weight", {64, 256}, rng),
        make_bf16_tensor("mlp.model.1.bias", {64}, rng),
        make_bf16_tensor("mlp.model.3.weight", {64, 256}, rng),
        make_bf16_tensor("mlp.model.3.bias", {64}, rng),
        make_bf16_tensor("depthformer.model.embedding_norm.weight", {64}, rng),
        make_bf16_tensor("mask_embedding", {64}, rng),
    };
    write_safetensors(aud_dir / "model.safetensors", aud_tensors);

    flm::lfm3::ConvertStats aud_st{};
    REQUIRE(flm::lfm3::ensure_lfm3_q4nx_ready(aud_dir.string(), {}, &aud_st) == true);
    REQUIRE(!aud_st.has_vision);
    REQUIRE(aud_st.has_audio);
    REQUIRE(aud_st.skipped_tensors == 2);
    // Second call must be a no-op since model.q4nx now exists and is up to date.
    REQUIRE(flm::lfm3::ensure_lfm3_q4nx_ready(aud_dir.string()) == false);

    // Updating model.safetensors newer than model.q4nx (both stale-q4nx and future-mtime clock skew)
    // must trigger reconversion once and then remain a no-op.
    {
        const auto st_time = std::filesystem::last_write_time(aud_dir / "model.safetensors");
        std::filesystem::last_write_time(aud_dir / "model.q4nx", st_time - std::chrono::seconds(5));
        flm::lfm3::ConvertStats reconv_st{};
        REQUIRE(flm::lfm3::ensure_lfm3_q4nx_ready(aud_dir.string(), {}, &reconv_st) == true);
        REQUIRE(reconv_st.has_audio);
        REQUIRE(flm::lfm3::ensure_lfm3_q4nx_ready(aud_dir.string()) == false);

        const auto q4_time = std::filesystem::last_write_time(aud_dir / "model.q4nx");
        std::filesystem::last_write_time(aud_dir / "model.safetensors", q4_time + std::chrono::seconds(5));
        flm::lfm3::ConvertStats future_st{};
        REQUIRE(flm::lfm3::ensure_lfm3_q4nx_ready(aud_dir.string(), {}, &future_st) == true);
        REQUIRE(future_st.has_audio);
        REQUIRE(flm::lfm3::ensure_lfm3_q4nx_ready(aud_dir.string()) == false);
    }

    const auto aud_hdr = read_q4nx_header(aud_dir / "model.q4nx", data_base);
    REQUIRE(aud_hdr.contains("model.token_embd.weight"));
    REQUIRE(aud_hdr.contains("lm_head.weight"));
    REQUIRE(aud_hdr.contains("audio_encoder.downsample.conv_in.weight"));
    REQUIRE(aud_hdr.contains("audio_encoder.lfm.layers.0.conv.in_proj.weight"));
    REQUIRE(aud_hdr.contains("audio_projector.layer_norm.weight"));
    REQUIRE(aud_hdr.contains("audio_projector.linear_1.weight"));
    REQUIRE(aud_hdr.contains("audio_projector.linear_2.weight"));

    // 3. --mm-bf16 keeps vision/audio projections in BF16 while quantizing text backbone to Q4_0 and lm_head to Q4_1.
    {
        flm::lfm3::ConvertOptions mm_bf16_opts{};
        mm_bf16_opts.multimodal_bf16 = true;
        const auto bf16_out = tmp_dir / "omni_mm_bf16.q4nx";
        const auto bf_st = flm::lfm3::convert_safetensors_to_q4nx(omni_in.string(), bf16_out.string(), mm_bf16_opts);
        REQUIRE(bf_st.q4_0_tensors == 1); // only language_model conv.in_proj
        REQUIRE(bf_st.q4_1_tensors == 1); // synthesized tied lm_head.weight
        const auto bf_hdr = read_q4nx_header(bf16_out, data_base);
        REQUIRE(bf_hdr.at("model.layers.0.conv.in_proj.weight").at("dtype") == "Q4NX");
        REQUIRE(bf_hdr.at("vision_tower.layers.0.conv.in_proj.weight").at("dtype") == "BF16");
        REQUIRE(bf_hdr.at("multi_modal_projector.linear_1.weight").at("dtype") == "BF16");
        REQUIRE(bf_hdr.at("audio_encoder.lfm.layers.0.self_attn.q_proj.weight").at("dtype") == "BF16");
        REQUIRE(bf_hdr.at("audio_projector.linear_1.weight").at("dtype") == "BF16");
    }

    // 4. F32 and F16 source tensor conversion round-trip.
    {
        auto make_f32 = [](const std::string& name, std::vector<size_t> shape, const std::vector<float>& vals) {
            SynthTensor t;
            t.name = name;
            t.dtype = "F32";
            t.shape = std::move(shape);
            t.bytes.resize(vals.size() * 4);
            std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
            return t;
        };
        auto f32_to_f16_bits = [](float v) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
            const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
            const uint32_t mant = (u >> 13) & 0x3FFu;
            if (exp <= 0) return sign;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | static_cast<uint16_t>(mant));
        };
        auto make_f16 = [&](const std::string& name, std::vector<size_t> shape, const std::vector<float>& vals) {
            SynthTensor t;
            t.name = name;
            t.dtype = "F16";
            t.shape = std::move(shape);
            t.bytes.resize(vals.size() * 2);
            uint16_t* p = reinterpret_cast<uint16_t*>(t.bytes.data());
            for (size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_f16_bits(vals[i]);
            return t;
        };
        std::vector<float> emb_vals(32 * 256);
        std::vector<float> norm_vals(256);
        std::vector<float> proj_vals(64 * 256);
        std::normal_distribution<float> d_norm(0.0f, 0.25f);
        for (float& v : emb_vals) v = d_norm(rng);
        for (float& v : norm_vals) v = 1.0f + 0.1f * d_norm(rng);
        for (float& v : proj_vals) v = d_norm(rng);

        const auto fp_in = tmp_dir / "fp_dtypes.safetensors";
        const auto fp_out = tmp_dir / "fp_dtypes.q4nx";
        write_safetensors(fp_in, {
            make_f32("model.language_model.embed_tokens.weight", {32, 256}, emb_vals),
            make_f16("model.language_model.embedding_norm.weight", {256}, norm_vals),
            make_f16("model.language_model.layers.0.conv.in_proj.weight", {64, 256}, proj_vals),
        });
        const auto fp_st = flm::lfm3::convert_safetensors_to_q4nx(fp_in.string(), fp_out.string());
        REQUIRE(fp_st.q4_0_tensors == 1);
        REQUIRE(fp_st.q4_1_tensors == 1);
        const auto fp_hdr = read_q4nx_header(fp_out, data_base);
        const auto norm_bytes = read_q4nx_tensor(fp_out, fp_hdr, data_base, "model.embedding_norm.weight");
        REQUIRE(norm_bytes.size() == 256 * 2);
        const uint16_t* norm_bf = reinterpret_cast<const uint16_t*>(norm_bytes.data());
        std::vector<float> norm_got(256);
        for (size_t i = 0; i < 256; ++i) norm_got[i] = flm::q4nx::bf2f(norm_bf[i]);
        REQUIRE(cosine_sim(norm_vals.data(), norm_got.data(), 256) >= 0.9999);
    }

    // 5. Converter rejects malformed headers, zero-sized shapes, and duplicate canonical names.
    {
        const auto bad_hdr_path = tmp_dir / "bad_hdr.safetensors";
        {
            const std::string arr = "[]";
            const uint64_t len = static_cast<uint64_t>(arr.size());
            std::ofstream out(bad_hdr_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&len), sizeof(len));
            out.write(arr.data(), static_cast<std::streamsize>(arr.size()));
        }
        bool threw = false;
        try {
            (void)flm::lfm3::convert_safetensors_to_q4nx(bad_hdr_path.string(), (tmp_dir / "bad_hdr.q4nx").string());
        } catch (const std::runtime_error&) { threw = true; }
        REQUIRE(threw);

        const auto zero_dim_path = tmp_dir / "zero_dim.safetensors";
        write_safetensors(zero_dim_path, {
            SynthTensor{"model.language_model.embedding_norm.weight", "BF16", {0, 256}, {}},
        });
        threw = false;
        try {
            (void)flm::lfm3::convert_safetensors_to_q4nx(zero_dim_path.string(), (tmp_dir / "zero_dim.q4nx").string());
        } catch (const std::runtime_error&) { threw = true; }
        REQUIRE(threw);

        const auto dup_path = tmp_dir / "dup_canonical.safetensors";
        write_safetensors(dup_path, {
            make_bf16_tensor("model.language_model.embedding_norm.weight", {256}, rng),
            make_bf16_tensor("model.embedding_norm.weight", {256}, rng),
        });
        threw = false;
        try {
            (void)flm::lfm3::convert_safetensors_to_q4nx(dup_path.string(), (tmp_dir / "dup_canonical.q4nx").string());
        } catch (const std::runtime_error&) { threw = true; }
        REQUIRE(threw);
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "  omni + legacy audio schema conversion ok\n";
}

void test_payload_mirror_identical() {
    const std::filesystem::path root(FLM_REPO_ROOT_STR);
    const auto p1 = root / "src/include/models/lfm3/lfm3_multimodal_payload.hpp";
    const auto p2 = root / "flm-dev-kit/FLM_DLL/include/models/lfm3/lfm3_multimodal_payload.hpp";
    std::ifstream f1(p1, std::ios::binary);
    std::ifstream f2(p2, std::ios::binary);
    REQUIRE(f1.is_open() && f2.is_open());
    std::string s1((std::istreambuf_iterator<char>(f1)), std::istreambuf_iterator<char>());
    std::string s2((std::istreambuf_iterator<char>(f2)), std::istreambuf_iterator<char>());
    REQUIRE(!s1.empty());
    REQUIRE(s1 == s2);
    std::cout << "  lfm3_multimodal_payload.hpp mirror byte-identical ok\n";
}

// -----------------------------------------------------------------------------
// Independent pure-FP32 reference helpers for Vision & Audio Encoder verification
// -----------------------------------------------------------------------------

std::vector<float> rand_vec(size_t n, float stddev, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<uint16_t> to_bf16_vec(const std::vector<float>& f) {
    std::vector<uint16_t> out(f.size());
    for (size_t i = 0; i < f.size(); ++i) out[i] = flm::q4nx::f2bf(f[i]);
    return out;
}

std::vector<float> from_bf16_vec(const std::vector<uint16_t>& b) {
    std::vector<float> out(b.size());
    for (size_t i = 0; i < b.size(); ++i) out[i] = flm::q4nx::bf2f(b[i]);
    return out;
}

std::vector<float> ref_linear(const std::vector<float>& x, int n, int in_d,
                              const std::vector<float>& w, int out_d,
                              const std::vector<float>* bias = nullptr) {
    std::vector<float> y(static_cast<size_t>(n) * out_d, 0.0f);
    for (int t = 0; t < n; ++t) {
        for (int o = 0; o < out_d; ++o) {
            double acc = bias ? static_cast<double>((*bias)[static_cast<size_t>(o)]) : 0.0;
            for (int k = 0; k < in_d; ++k) {
                acc += static_cast<double>(x[static_cast<size_t>(t) * in_d + k]) *
                       static_cast<double>(w[static_cast<size_t>(o) * in_d + k]);
            }
            y[static_cast<size_t>(t) * out_d + o] = static_cast<float>(acc);
        }
    }
    return y;
}

std::vector<float> ref_rmsnorm(const std::vector<float>& x, int n, int d,
                               const std::vector<float>& w, float eps) {
    std::vector<float> y(static_cast<size_t>(n) * d);
    for (int t = 0; t < n; ++t) {
        double ss = 0.0;
        for (int i = 0; i < d; ++i) {
            const double v = x[static_cast<size_t>(t) * d + i];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) + static_cast<double>(eps));
        for (int i = 0; i < d; ++i) {
            y[static_cast<size_t>(t) * d + i] = static_cast<float>(x[static_cast<size_t>(t) * d + i] * inv * w[static_cast<size_t>(i)]);
        }
    }
    return y;
}

std::vector<float> ref_layernorm(const std::vector<float>& x, int n, int d,
                                 const std::vector<float>& w, const std::vector<float>& b, float eps) {
    std::vector<float> y(static_cast<size_t>(n) * d);
    for (int t = 0; t < n; ++t) {
        double mean = 0.0;
        for (int i = 0; i < d; ++i) mean += x[static_cast<size_t>(t) * d + i];
        mean /= static_cast<double>(d);
        double var = 0.0;
        for (int i = 0; i < d; ++i) {
            const double diff = x[static_cast<size_t>(t) * d + i] - mean;
            var += diff * diff;
        }
        const double inv = 1.0 / std::sqrt(var / static_cast<double>(d) + static_cast<double>(eps));
        for (int i = 0; i < d; ++i) {
            y[static_cast<size_t>(t) * d + i] = static_cast<float>((x[static_cast<size_t>(t) * d + i] - mean) * inv * w[static_cast<size_t>(i)] + b[static_cast<size_t>(i)]);
        }
    }
    return y;
}

void set_flex_from_fp32(flm::lfm3::FlexWeight& dst, int rows, int cols, const std::vector<float>& w, bool use_q4) {
    if (use_q4) {
        std::vector<uint8_t> qb;
        flm::lfm3::quantize_matrix_q4nx(w.data(), rows, cols, /*is_signed=*/true, qb);
        dst.set_q4nx(rows, cols, std::move(qb), /*is_signed=*/true);
    } else {
        dst.set_bf16(rows, cols, to_bf16_vec(w));
    }
}

std::vector<float> dequant_flex_to_fp32(const flm::lfm3::FlexWeight& fw) {
    if (!fw.is_q4nx) return from_bf16_vec(fw.bf16_storage);
    std::vector<float> out(static_cast<size_t>(fw.rows) * fw.cols);
    std::vector<float> blk_row(static_cast<size_t>(fw.cols) * flm::q4nx::QB_ROWS);
    for (int rb = 0; rb < fw.rows / flm::q4nx::QB_ROWS; ++rb) {
        flm::q4nx::dequant_block_row(blk_row.data(), fw.q4_view, rb);
        for (int r = 0; r < flm::q4nx::QB_ROWS; ++r) {
            for (int c = 0; c < fw.cols; ++c) {
                out[static_cast<size_t>(rb * flm::q4nx::QB_ROWS + r) * fw.cols + c] =
                    blk_row[static_cast<size_t>(c) * flm::q4nx::QB_ROWS + r];
            }
        }
    }
    return out;
}

void test_vision_encoder_vs_fp32_oracle() {
    std::mt19937 rng(777);

    // Non-square grid (4x6 = 24 patches -> 6 soft tokens) catches any H/W swap bugs.
    const int grid_h = 4, grid_w = 6, merge = 2;
    const int N = grid_h * grid_w;
    const int num_tokens = N / (merge * merge);
    const int D = 256, I = 256, nh = 8, nkv = 4, DH = 32, DK = nkv * DH, K = 3;
    const int patch_size = 4, t_patch = 2, in_ch = 3;
    const int patch_dim = in_ch * t_patch * patch_size * patch_size; // 96 (BF16 patchifier)
    const int proj_H = 256, text_D = 256;
    const float eps = 1e-5f;
    const float proj_eps = 1e-6f;
    const double theta = 1000000.0;

    // Generate FP32 weights
    const auto w_patch = rand_vec(static_cast<size_t>(D) * patch_dim, 0.1f, rng);
    const auto w_emb_norm = rand_vec(static_cast<size_t>(D), 0.1f, rng);
    // Layer 0: Conv2d; Layer 1: Bidirectional Full Attention
    struct RefVisLayer {
        bool is_attn;
        std::vector<float> op_norm, ffn_norm;
        std::vector<float> conv_in, conv_out, spatial_conv;
        std::vector<float> q_w, k_w, v_w, o_w, q_norm, k_norm;
        std::vector<float> w1, w3, w2;
    };
    std::vector<RefVisLayer> rlayers(2);
    for (int li = 0; li < 2; ++li) {
        auto& l = rlayers[static_cast<size_t>(li)];
        l.is_attn = (li == 1);
        l.op_norm = rand_vec(D, 0.15f, rng);
        l.ffn_norm = rand_vec(D, 0.15f, rng);
        for (float& v : l.op_norm) v += 1.0f;
        for (float& v : l.ffn_norm) v += 1.0f;
        l.w1 = rand_vec(static_cast<size_t>(I) * D, 0.06f, rng);
        l.w3 = rand_vec(static_cast<size_t>(I) * D, 0.06f, rng);
        l.w2 = rand_vec(static_cast<size_t>(D) * I, 0.06f, rng);
        if (l.is_attn) {
            l.q_w = rand_vec(static_cast<size_t>(D) * D, 0.06f, rng);
            l.k_w = rand_vec(static_cast<size_t>(DK) * D, 0.06f, rng);
            l.v_w = rand_vec(static_cast<size_t>(DK) * D, 0.06f, rng);
            l.o_w = rand_vec(static_cast<size_t>(D) * D, 0.06f, rng);
            l.q_norm = rand_vec(DH, 0.1f, rng);
            l.k_norm = rand_vec(DH, 0.1f, rng);
            for (float& v : l.q_norm) v += 1.0f;
            for (float& v : l.k_norm) v += 1.0f;
        } else {
            l.conv_in = rand_vec(static_cast<size_t>(3 * D) * D, 0.06f, rng);
            l.conv_out = rand_vec(static_cast<size_t>(D) * D, 0.06f, rng);
            l.spatial_conv = rand_vec(static_cast<size_t>(D) * K * K, 0.15f, rng);
        }
    }
    auto w_emb_norm_unit = w_emb_norm;
    for (float& v : w_emb_norm_unit) v += 1.0f;
    auto p_ln_w = rand_vec(D, 0.1f, rng);
    for (float& v : p_ln_w) v += 1.0f;
    const auto p_ln_b = rand_vec(D, 0.05f, rng);
    const auto p_l1_w = rand_vec(static_cast<size_t>(proj_H) * (D * merge * merge), 0.03f, rng);
    const auto p_l1_b = rand_vec(proj_H, 0.05f, rng);
    const auto p_l2_w = rand_vec(static_cast<size_t>(text_D) * proj_H, 0.06f, rng);
    const auto p_l2_b = rand_vec(text_D, 0.05f, rng);

    const auto x_in_f = rand_vec(static_cast<size_t>(N) * patch_dim, 0.5f, rng);
    flm::lfm3::VisionImageInput img;
    img.grid_h = grid_h;
    img.grid_w = grid_w;
    img.num_soft_tokens = num_tokens;
    img.patches = to_bf16_vec(x_in_f);

    // Pure-FP32 oracle lambda following modeling_lfm3_vl.py directly
    auto run_vis_oracle = [&](const std::vector<RefVisLayer>& olayers,
                              const std::vector<float>& ol1_w, const std::vector<float>& ol2_w) {
        const auto x_in_q = from_bf16_vec(img.patches);
        auto x = ref_rmsnorm(ref_linear(x_in_q, N, patch_dim, w_patch, D), N, D, w_emb_norm_unit, eps);

        // 2D axial position coordinates in merge-block order: (bh, bw, ih, iw)
        std::vector<int> pos_h(N), pos_w(N);
        {
            int p = 0;
            for (int bh = 0; bh < grid_h / merge; ++bh)
                for (int bw = 0; bw < grid_w / merge; ++bw)
                    for (int ih = 0; ih < merge; ++ih)
                        for (int iw = 0; iw < merge; ++iw) {
                            pos_h[static_cast<size_t>(p)] = bh * merge + ih;
                            pos_w[static_cast<size_t>(p)] = bw * merge + iw;
                            ++p;
                        }
        }

        for (int li = 0; li < 2; ++li) {
            const auto& l = olayers[static_cast<size_t>(li)];
            auto h = ref_rmsnorm(x, N, D, l.op_norm, eps);
            std::vector<float> mix;
            if (l.is_attn) {
                auto q = ref_linear(h, N, D, l.q_w, D);
                auto k = ref_linear(h, N, D, l.k_w, DK);
                auto v = ref_linear(h, N, D, l.v_w, DK);
                const int spatial_dim = DH / 2;
                const int axis_freqs = spatial_dim / 2;
                std::vector<double> inv_f(axis_freqs);
                for (int i = 0; i < axis_freqs; ++i) {
                    inv_f[static_cast<size_t>(i)] = 1.0 / std::pow(theta, static_cast<double>(2 * i) / spatial_dim);
                }
                auto apply_head_norm_rope = [&](std::vector<float>& tbuf, int n_heads, const std::vector<float>& nw) {
                    for (int t = 0; t < N; ++t) {
                        std::vector<double> c(DH), s(DH);
                        for (int i = 0; i < axis_freqs; ++i) {
                            const double ah = pos_h[static_cast<size_t>(t)] * inv_f[static_cast<size_t>(i)];
                            const double aw = pos_w[static_cast<size_t>(t)] * inv_f[static_cast<size_t>(i)];
                            c[static_cast<size_t>(i)] = std::cos(ah);
                            s[static_cast<size_t>(i)] = std::sin(ah);
                            c[static_cast<size_t>(axis_freqs + i)] = std::cos(aw);
                            s[static_cast<size_t>(axis_freqs + i)] = std::sin(aw);
                            c[static_cast<size_t>(spatial_dim + i)] = std::cos(ah);
                            s[static_cast<size_t>(spatial_dim + i)] = std::sin(ah);
                            c[static_cast<size_t>(spatial_dim + axis_freqs + i)] = std::cos(aw);
                            s[static_cast<size_t>(spatial_dim + axis_freqs + i)] = std::sin(aw);
                        }
                        for (int hd = 0; hd < n_heads; ++hd) {
                            float* hp = &tbuf[(static_cast<size_t>(t) * n_heads + hd) * DH];
                            double ss = 0.0;
                            for (int d = 0; d < DH; ++d) ss += static_cast<double>(hp[d]) * hp[d];
                            const double inv = 1.0 / std::sqrt(ss / DH + eps);
                            std::vector<double> tmp(DH);
                            for (int d = 0; d < DH; ++d) tmp[static_cast<size_t>(d)] = hp[d] * inv * nw[static_cast<size_t>(d)];
                            for (int d = 0; d < spatial_dim; ++d) {
                                const double a = tmp[static_cast<size_t>(d)];
                                const double b = tmp[static_cast<size_t>(d + spatial_dim)];
                                hp[d] = static_cast<float>(a * c[static_cast<size_t>(d)] - b * s[static_cast<size_t>(d)]);
                                hp[d + spatial_dim] = static_cast<float>(b * c[static_cast<size_t>(d + spatial_dim)] + a * s[static_cast<size_t>(d + spatial_dim)]);
                            }
                        }
                    }
                };
                apply_head_norm_rope(q, nh, l.q_norm);
                apply_head_norm_rope(k, nkv, l.k_norm);

                std::vector<float> ao(static_cast<size_t>(N) * D, 0.0f);
                const double scale = 1.0 / std::sqrt(static_cast<double>(DH));
                const int rep = nh / nkv;
                for (int t = 0; t < N; ++t) {
                    for (int hd = 0; hd < nh; ++hd) {
                        const int kh = hd / rep;
                        std::vector<double> sc(N);
                        double mx = -1e300;
                        for (int j = 0; j < N; ++j) {
                            double dot = 0.0;
                            for (int d = 0; d < DH; ++d) {
                                dot += static_cast<double>(q[(static_cast<size_t>(t) * nh + hd) * DH + d]) *
                                       static_cast<double>(k[(static_cast<size_t>(j) * nkv + kh) * DH + d]);
                            }
                            sc[static_cast<size_t>(j)] = dot * scale;
                            mx = std::max(mx, sc[static_cast<size_t>(j)]);
                        }
                        double sum = 0.0;
                        for (int j = 0; j < N; ++j) { sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mx); sum += sc[static_cast<size_t>(j)]; }
                        for (int d = 0; d < DH; ++d) {
                            double acc = 0.0;
                            for (int j = 0; j < N; ++j) {
                                acc += (sc[static_cast<size_t>(j)] / sum) * v[(static_cast<size_t>(j) * nkv + kh) * DH + d];
                            }
                            ao[(static_cast<size_t>(t) * nh + hd) * DH + d] = static_cast<float>(acc);
                        }
                    }
                }
                mix = ref_linear(ao, N, D, l.o_w, D);
            } else {
                auto bcx = ref_linear(h, N, D, l.conv_in, 3 * D);
                std::vector<float> raster(static_cast<size_t>(D) * grid_h * grid_w, 0.0f);
                for (int p = 0; p < N; ++p) {
                    const int r = pos_h[static_cast<size_t>(p)];
                    const int c = pos_w[static_cast<size_t>(p)];
                    for (int d = 0; d < D; ++d) {
                        raster[(static_cast<size_t>(d) * grid_h + r) * grid_w + c] =
                            bcx[static_cast<size_t>(p) * 3 * D + d] * bcx[static_cast<size_t>(p) * 3 * D + 2 * D + d];
                    }
                }
                std::vector<float> cy(static_cast<size_t>(N) * D, 0.0f);
                for (int p = 0; p < N; ++p) {
                    const int r = pos_h[static_cast<size_t>(p)];
                    const int c = pos_w[static_cast<size_t>(p)];
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int kh = 0; kh < K; ++kh) {
                            const int rr = r + kh - 1;
                            if (rr < 0 || rr >= grid_h) continue;
                            for (int kw = 0; kw < K; ++kw) {
                                const int cc = c + kw - 1;
                                if (cc < 0 || cc >= grid_w) continue;
                                acc += static_cast<double>(l.spatial_conv[(static_cast<size_t>(d) * K + kh) * K + kw]) *
                                       static_cast<double>(raster[(static_cast<size_t>(d) * grid_h + rr) * grid_w + cc]);
                            }
                        }
                        cy[static_cast<size_t>(p) * D + d] = static_cast<float>(acc * bcx[static_cast<size_t>(p) * 3 * D + D + d]);
                    }
                }
                mix = ref_linear(cy, N, D, l.conv_out, D);
            }
            for (size_t i = 0; i < x.size(); ++i) x[i] += mix[i];

            auto hn = ref_rmsnorm(x, N, D, l.ffn_norm, eps);
            auto a1 = ref_linear(hn, N, D, l.w1, I);
            auto a3 = ref_linear(hn, N, D, l.w3, I);
            for (size_t i = 0; i < a1.size(); ++i) {
                const float s = a1[i] / (1.0f + std::exp(-a1[i]));
                a1[i] = s * a3[i];
            }
            auto ffn_out = ref_linear(a1, N, I, l.w2, D);
            for (size_t i = 0; i < x.size(); ++i) x[i] += ffn_out[i];
        }

        auto x_ln = ref_layernorm(x, N, D, p_ln_w, p_ln_b, proj_eps);
        auto p1 = ref_linear(x_ln, num_tokens, D * merge * merge, ol1_w, proj_H, &p_l1_b);
        for (float& v : p1) v = flm::lfm3::exact_gelu_f32(v);
        return ref_linear(p1, num_tokens, proj_H, ol2_w, text_D, &p_l2_b);
    };
    const auto ref_out = run_vis_oracle(rlayers, p_l1_w, p_l2_w);

    // Run Lfm3VisionEncoder in both BF16 and Q4_0 modes
    for (bool use_q4 : {false, true}) {
        flm::lfm3::Lfm3VisionEncoder enc;
        enc.cfg.hidden_size = D;
        enc.cfg.intermediate_size = I;
        enc.cfg.num_hidden_layers = 2;
        enc.cfg.num_attention_heads = nh;
        enc.cfg.num_key_value_heads = nkv;
        enc.cfg.patch_size = patch_size;
        enc.cfg.temporal_patch_size = t_patch;
        enc.cfg.in_channels = in_ch;
        enc.cfg.spatial_merge_size = merge;
        enc.cfg.conv_kernel_size = K;
        enc.cfg.norm_eps = eps;
        enc.cfg.rope_theta = theta;
        enc.cfg.is_attention_layer = {false, true};
        enc.cfg.downsample_factor = merge;
        enc.cfg.projector_hidden_size = proj_H;
        enc.cfg.text_hidden_size = text_D;
        enc.cfg.projector_layer_norm_eps = proj_eps;

        // Patchifier is always BF16 (matching converter policy)
        enc.patchifier.set_bf16(D, patch_dim, to_bf16_vec(w_patch));
        enc.embedding_norm = to_bf16_vec(w_emb_norm_unit);
        enc.layers.resize(2);
        for (int li = 0; li < 2; ++li) {
            const auto& rl = rlayers[static_cast<size_t>(li)];
            auto& lw = enc.layers[static_cast<size_t>(li)];
            lw.is_attention = rl.is_attn;
            lw.operator_norm = to_bf16_vec(rl.op_norm);
            lw.ffn_norm = to_bf16_vec(rl.ffn_norm);
            set_flex_from_fp32(lw.w1, I, D, rl.w1, use_q4);
            set_flex_from_fp32(lw.w3, I, D, rl.w3, use_q4);
            set_flex_from_fp32(lw.w2, D, I, rl.w2, use_q4);
            if (rl.is_attn) {
                set_flex_from_fp32(lw.q_proj, D, D, rl.q_w, use_q4);
                set_flex_from_fp32(lw.k_proj, DK, D, rl.k_w, use_q4);
                set_flex_from_fp32(lw.v_proj, DK, D, rl.v_w, use_q4);
                set_flex_from_fp32(lw.out_proj, D, D, rl.o_w, use_q4);
                lw.q_layernorm = to_bf16_vec(rl.q_norm);
                lw.k_layernorm = to_bf16_vec(rl.k_norm);
            } else {
                set_flex_from_fp32(lw.conv_in, 3 * D, D, rl.conv_in, use_q4);
                set_flex_from_fp32(lw.conv_out, D, D, rl.conv_out, use_q4);
                lw.spatial_conv = to_bf16_vec(rl.spatial_conv);
            }
        }
        enc.proj_ln_weight = to_bf16_vec(p_ln_w);
        enc.proj_ln_bias = to_bf16_vec(p_ln_b);
        set_flex_from_fp32(enc.proj_linear_1, proj_H, D * merge * merge, p_l1_w, use_q4);
        enc.proj_linear_1_bias = to_bf16_vec(p_l1_b);
        set_flex_from_fp32(enc.proj_linear_2, text_D, proj_H, p_l2_w, use_q4);
        enc.proj_linear_2_bias = to_bf16_vec(p_l2_b);
        enc.loaded = true;

        int q4_calls = 0, bf16_calls = 0;
        flm::lfm3::Q4LinearFn q4_fn = [&](uint16_t* y, int ldy, const flm::q4nx::qmat& W,
                                          const uint16_t* xin, int ldx, int n, const char*) {
            ++q4_calls;
            flm::q4nx::matmul(y, ldy, W, xin, ldx, n);
        };
        flm::lfm3::Bf16LinearFn bf16_fn = [&](uint16_t* y, int ldy, const uint16_t* W, int out_d, int in_d,
                                              const uint16_t* xin, int ldx, int n, const char*) {
            ++bf16_calls;
            flm::q4nx::dense_bf16_matmul(y, ldy, W, in_d, xin, ldx, n, in_d, out_d);
        };

        const auto out_bf = enc.encode_image(img, q4_fn, bf16_fn);
        REQUIRE(out_bf.size() == static_cast<size_t>(num_tokens) * text_D);
        const auto out_f = from_bf16_vec(out_bf);
        const double cos = cosine_sim(ref_out.data(), out_f.data(), ref_out.size());
        std::cout << "  vision encoder (" << (use_q4 ? "Q4_0" : "BF16") << ") cosine=" << cos
                  << " (q4_calls=" << q4_calls << " bf16_calls=" << bf16_calls << ")\n";
        if (use_q4) {
            REQUIRE(q4_calls == 14);
            REQUIRE(bf16_calls == 1); // patchifier
            REQUIRE(cos >= 0.980);
            // Also verify exact execution against dequantized-weight FP32 oracle (>= 0.9998)
            auto dq_layers = rlayers;
            for (int li = 0; li < 2; ++li) {
                auto& dl = dq_layers[static_cast<size_t>(li)];
                const auto& lw = enc.layers[static_cast<size_t>(li)];
                dl.w1 = dequant_flex_to_fp32(lw.w1);
                dl.w3 = dequant_flex_to_fp32(lw.w3);
                dl.w2 = dequant_flex_to_fp32(lw.w2);
                if (dl.is_attn) {
                    dl.q_w = dequant_flex_to_fp32(lw.q_proj);
                    dl.k_w = dequant_flex_to_fp32(lw.k_proj);
                    dl.v_w = dequant_flex_to_fp32(lw.v_proj);
                    dl.o_w = dequant_flex_to_fp32(lw.out_proj);
                } else {
                    dl.conv_in = dequant_flex_to_fp32(lw.conv_in);
                    dl.conv_out = dequant_flex_to_fp32(lw.conv_out);
                }
            }
            const auto dq_ref = run_vis_oracle(dq_layers, dequant_flex_to_fp32(enc.proj_linear_1),
                                               dequant_flex_to_fp32(enc.proj_linear_2));
            const double cos_dq = cosine_sim(dq_ref.data(), out_f.data(), dq_ref.size());
            std::cout << "  vision encoder (Q4_0 vs dequantized FP32 oracle) cosine=" << cos_dq << "\n";
            REQUIRE(cos_dq >= 0.9998);
        } else {
            REQUIRE(q4_calls == 0);
            REQUIRE(bf16_calls == 15);
            REQUIRE(cos >= 0.9999);
        }

        // Error path validation (invalid grid / mismatched buffer / unloaded)
        if (!use_q4) {
            auto bad_grid = img;
            bad_grid.grid_h = 3;
            bool threw = false;
            try { (void)enc.encode_image(bad_grid, q4_fn, bf16_fn); } catch (const std::runtime_error&) { threw = true; }
            REQUIRE(threw);

            auto bad_buf = img;
            bad_buf.patches.pop_back();
            threw = false;
            try { (void)enc.encode_image(bad_buf, q4_fn, bf16_fn); } catch (const std::runtime_error&) { threw = true; }
            REQUIRE(threw);

            enc.loaded = false;
            threw = false;
            try { (void)enc.encode_image(img, q4_fn, bf16_fn); } catch (const std::runtime_error&) { threw = true; }
            REQUIRE(threw);

            enc.loaded = true;
            enc.cfg.downsample_factor = 0;
            threw = false;
            try { (void)enc.encode_image(img, q4_fn, bf16_fn); } catch (const std::runtime_error&) { threw = true; }
            REQUIRE(threw);
        }
    }
}

void test_audio_encoder_vs_fp32_oracle() {
    std::mt19937 rng(888);

    // Odd T_frames=43 -> T1=22, T2=11, T3=6 (> sliding_window=3) tests odd-length convs + SWA truncation!
    const int M0 = 32, T0 = 43;
    const int C = 64, flat_dim = (M0 / 8) * C; // 256
    const int D = 256, I = 256, nh = 8, nkv = 4, DH = 32, DK = nkv * DH, K = 3, swa = 3;
    const int text_D = 256;
    const float eps = 1e-5f;
    const double theta = 1000000.0;

    // Downsampler weights
    const auto w_cin = rand_vec(static_cast<size_t>(C) * 9, 0.12f, rng);
    const auto b_cin = rand_vec(C, 0.03f, rng);
    const auto w_cmid = rand_vec(static_cast<size_t>(C) * 9, 0.12f, rng);
    const auto b_cmid = rand_vec(C, 0.03f, rng);
    const auto w_lmid = rand_vec(static_cast<size_t>(C) * C, 0.08f, rng);
    const auto b_lmid = rand_vec(C, 0.03f, rng);
    const auto w_cend = rand_vec(static_cast<size_t>(C) * 9, 0.12f, rng);
    const auto b_cend = rand_vec(C, 0.03f, rng);
    const auto w_lend = rand_vec(static_cast<size_t>(C) * C, 0.08f, rng);
    const auto b_lend = rand_vec(C, 0.03f, rng);
    const auto w_lout = rand_vec(static_cast<size_t>(D) * flat_dim, 0.06f, rng);
    const auto b_lout = rand_vec(D, 0.03f, rng);

    // 2 LFM2 layers: layer 0 = causal conv1d, layer 1 = causal SWA GQA
    struct RefAudLayer {
        bool is_attn;
        std::vector<float> op_norm, ffn_norm;
        std::vector<float> conv_in, conv_out, conv_taps;
        std::vector<float> q_w, k_w, v_w, o_w, q_norm, k_norm;
        std::vector<float> w1, w3, w2;
    };
    std::vector<RefAudLayer> rlayers(2);
    for (int li = 0; li < 2; ++li) {
        auto& l = rlayers[static_cast<size_t>(li)];
        l.is_attn = (li == 1);
        l.op_norm = rand_vec(D, 0.12f, rng);
        l.ffn_norm = rand_vec(D, 0.12f, rng);
        for (float& v : l.op_norm) v += 1.0f;
        for (float& v : l.ffn_norm) v += 1.0f;
        l.w1 = rand_vec(static_cast<size_t>(I) * D, 0.06f, rng);
        l.w3 = rand_vec(static_cast<size_t>(I) * D, 0.06f, rng);
        l.w2 = rand_vec(static_cast<size_t>(D) * I, 0.06f, rng);
        if (l.is_attn) {
            l.q_w = rand_vec(static_cast<size_t>(D) * D, 0.06f, rng);
            l.k_w = rand_vec(static_cast<size_t>(DK) * D, 0.06f, rng);
            l.v_w = rand_vec(static_cast<size_t>(DK) * D, 0.06f, rng);
            l.o_w = rand_vec(static_cast<size_t>(D) * D, 0.06f, rng);
            l.q_norm = rand_vec(DH, 0.1f, rng);
            l.k_norm = rand_vec(DH, 0.1f, rng);
            for (float& v : l.q_norm) v += 1.0f;
            for (float& v : l.k_norm) v += 1.0f;
        } else {
            l.conv_in = rand_vec(static_cast<size_t>(3 * D) * D, 0.06f, rng);
            l.conv_out = rand_vec(static_cast<size_t>(D) * D, 0.06f, rng);
            l.conv_taps = rand_vec(static_cast<size_t>(D) * K, 0.15f, rng);
        }
    }
    auto w_final = rand_vec(D, 0.1f, rng);
    for (float& v : w_final) v += 1.0f;
    auto p_ln_w = rand_vec(D, 0.1f, rng);
    for (float& v : p_ln_w) v += 1.0f;
    const auto p_ln_b = rand_vec(D, 0.05f, rng);
    const auto p_l1_w = rand_vec(static_cast<size_t>(text_D) * D, 0.06f, rng);
    const auto p_l1_b = rand_vec(text_D, 0.05f, rng);
    const auto p_l2_w = rand_vec(static_cast<size_t>(text_D) * text_D, 0.06f, rng);
    const auto p_l2_b = rand_vec(text_D, 0.05f, rng);

    flm::lfm3::AudioClipInput clip;
    clip.num_mel_bins = M0;
    clip.num_frames = T0;
    clip.num_soft_tokens = (T0 + 7) / 8;
    clip.mel_features = rand_vec(static_cast<size_t>(M0) * T0, 0.5f, rng);

    // Independent PyTorch-layout (C, M, T) FP32 reference for Lfm3OmniDownsampler + LFM2 + Projector
    auto ref_conv2d_s2 = [](const std::vector<float>& in, int Cin, int Mi, int Ti,
                            const std::vector<float>& w, const std::vector<float>& b,
                            int Cout, bool depthwise, int& Mo, int& To) {
        Mo = (Mi + 1) / 2;
        To = (Ti + 1) / 2;
        std::vector<float> out(static_cast<size_t>(Cout) * Mo * To, 0.0f);
        for (int co = 0; co < Cout; ++co) {
            for (int m = 0; m < Mo; ++m) {
                for (int t = 0; t < To; ++t) {
                    double acc = b[static_cast<size_t>(co)];
                    const int c_lo = depthwise ? co : 0;
                    const int c_hi = depthwise ? (co + 1) : Cin;
                    for (int ci = c_lo; ci < c_hi; ++ci) {
                        const int wc_idx = depthwise ? 0 : ci;
                        const int c_in_per_grp = depthwise ? 1 : Cin;
                        for (int km = 0; km < 3; ++km) {
                            const int mi = m * 2 + km - 1;
                            if (mi < 0 || mi >= Mi) continue;
                            for (int kt = 0; kt < 3; ++kt) {
                                const int ti = t * 2 + kt - 1;
                                if (ti < 0 || ti >= Ti) continue;
                                acc += static_cast<double>(w[((static_cast<size_t>(co) * c_in_per_grp + wc_idx) * 3 + km) * 3 + kt]) *
                                       static_cast<double>(in[(static_cast<size_t>(ci) * Mi + mi) * Ti + ti]);
                            }
                        }
                    }
                    out[(static_cast<size_t>(co) * Mo + m) * To + t] = static_cast<float>(acc);
                }
            }
        }
        return out;
    };
    auto ref_pw1x1_silu = [](const std::vector<float>& in, int Cch, int M, int T,
                             const std::vector<float>& w, const std::vector<float>& b) {
        std::vector<float> out(static_cast<size_t>(Cch) * M * T, 0.0f);
        for (int co = 0; co < Cch; ++co) {
            for (int m = 0; m < M; ++m) {
                for (int t = 0; t < T; ++t) {
                    double acc = b[static_cast<size_t>(co)];
                    for (int ci = 0; ci < Cch; ++ci) {
                        acc += static_cast<double>(w[static_cast<size_t>(co) * Cch + ci]) *
                               static_cast<double>(in[(static_cast<size_t>(ci) * M + m) * T + t]);
                    }
                    const float v = static_cast<float>(acc);
                    out[(static_cast<size_t>(co) * M + m) * T + t] = v / (1.0f + std::exp(-v));
                }
            }
        }
        return out;
    };

    int M1, T1, M2, T2, M3, T3;
    auto s1 = ref_conv2d_s2(clip.mel_features, 1, M0, T0, w_cin, b_cin, C, false, M1, T1);
    for (float& v : s1) v = v / (1.0f + std::exp(-v));
    auto s2_dw = ref_conv2d_s2(s1, C, M1, T1, w_cmid, b_cmid, C, true, M2, T2);
    auto s2 = ref_pw1x1_silu(s2_dw, C, M2, T2, w_lmid, b_lmid);
    auto s3_dw = ref_conv2d_s2(s2, C, M2, T2, w_cend, b_cend, C, true, M3, T3);
    auto s3 = ref_pw1x1_silu(s3_dw, C, M3, T3, w_lend, b_lend);
    REQUIRE(T3 == clip.num_soft_tokens);
    REQUIRE(M3 == M0 / 8);

    // flatten(1, 2) on (C, M3, T3) -> transpose -> [T3, C*M3]
    std::vector<float> flat(static_cast<size_t>(T3) * flat_dim);
    for (int t = 0; t < T3; ++t) {
        for (int c = 0; c < C; ++c) {
            for (int m = 0; m < M3; ++m) {
                flat[static_cast<size_t>(t) * flat_dim + c * M3 + m] =
                    s3[(static_cast<size_t>(c) * M3 + m) * T3 + t];
            }
        }
    }
    // 2 LFM2 layers + projector in pure FP32 (parameterized for unquantized & dequantized oracle checks)
    auto run_aud_tail_oracle = [&](std::vector<float> x_start, const std::vector<RefAudLayer>& olayers,
                                   const std::vector<float>& ol1_w, const std::vector<float>& ol2_w) {
        auto x = std::move(x_start);
        const int half_dh = DH / 2;
        std::vector<double> inv_f(half_dh);
        for (int i = 0; i < half_dh; ++i) inv_f[static_cast<size_t>(i)] = 1.0 / std::pow(theta, static_cast<double>(2 * i) / DH);

        for (int li = 0; li < 2; ++li) {
            const auto& l = olayers[static_cast<size_t>(li)];
            auto h = ref_rmsnorm(x, T3, D, l.op_norm, eps);
            std::vector<float> mix;
            if (l.is_attn) {
                auto q = ref_linear(h, T3, D, l.q_w, D);
                auto k = ref_linear(h, T3, D, l.k_w, DK);
                auto v = ref_linear(h, T3, D, l.v_w, DK);
                auto norm_rope_1d = [&](std::vector<float>& tbuf, int n_heads, const std::vector<float>& nw) {
                    for (int t = 0; t < T3; ++t) {
                        for (int hd = 0; hd < n_heads; ++hd) {
                            float* hp = &tbuf[(static_cast<size_t>(t) * n_heads + hd) * DH];
                            double ss = 0.0;
                            for (int d = 0; d < DH; ++d) ss += static_cast<double>(hp[d]) * hp[d];
                            const double inv = 1.0 / std::sqrt(ss / DH + eps);
                            std::vector<double> tmp(DH);
                            for (int d = 0; d < DH; ++d) tmp[static_cast<size_t>(d)] = hp[d] * inv * nw[static_cast<size_t>(d)];
                            for (int d = 0; d < half_dh; ++d) {
                                const double ang = t * inv_f[static_cast<size_t>(d)];
                                const double c = std::cos(ang), s = std::sin(ang);
                                const double a = tmp[static_cast<size_t>(d)], b = tmp[static_cast<size_t>(d + half_dh)];
                                hp[d] = static_cast<float>(a * c - b * s);
                                hp[d + half_dh] = static_cast<float>(b * c + a * s);
                            }
                        }
                    }
                };
                norm_rope_1d(q, nh, l.q_norm);
                norm_rope_1d(k, nkv, l.k_norm);

                std::vector<float> ao(static_cast<size_t>(T3) * D, 0.0f);
                const double scale = 1.0 / std::sqrt(static_cast<double>(DH));
                const int rep = nh / nkv;
                for (int t = 0; t < T3; ++t) {
                    const int lo = std::max(0, t - swa + 1);
                    for (int hd = 0; hd < nh; ++hd) {
                        const int kh = hd / rep;
                        std::vector<double> sc(static_cast<size_t>(t - lo + 1));
                        double mx = -1e300;
                        for (int j = lo; j <= t; ++j) {
                            double dot = 0.0;
                            for (int d = 0; d < DH; ++d) {
                                dot += static_cast<double>(q[(static_cast<size_t>(t) * nh + hd) * DH + d]) *
                                       static_cast<double>(k[(static_cast<size_t>(j) * nkv + kh) * DH + d]);
                            }
                            sc[static_cast<size_t>(j - lo)] = dot * scale;
                            mx = std::max(mx, sc[static_cast<size_t>(j - lo)]);
                        }
                        double sum = 0.0;
                        for (double& e : sc) { e = std::exp(e - mx); sum += e; }
                        for (int d = 0; d < DH; ++d) {
                            double acc = 0.0;
                            for (int j = lo; j <= t; ++j) {
                                acc += (sc[static_cast<size_t>(j - lo)] / sum) * v[(static_cast<size_t>(j) * nkv + kh) * DH + d];
                            }
                            ao[(static_cast<size_t>(t) * nh + hd) * DH + d] = static_cast<float>(acc);
                        }
                    }
                }
                mix = ref_linear(ao, T3, D, l.o_w, D);
            } else {
                auto bcx = ref_linear(h, T3, D, l.conv_in, 3 * D);
                std::vector<float> bx(static_cast<size_t>(T3) * D);
                for (int t = 0; t < T3; ++t)
                    for (int d = 0; d < D; ++d)
                        bx[static_cast<size_t>(t) * D + d] = bcx[static_cast<size_t>(t) * 3 * D + d] * bcx[static_cast<size_t>(t) * 3 * D + 2 * D + d];
                std::vector<float> cy(static_cast<size_t>(T3) * D, 0.0f);
                for (int t = 0; t < T3; ++t) {
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int k_i = 0; k_i < K; ++k_i) {
                            const int src_t = t + k_i - (K - 1);
                            if (src_t >= 0) {
                                acc += static_cast<double>(l.conv_taps[static_cast<size_t>(d) * K + k_i]) *
                                       static_cast<double>(bx[static_cast<size_t>(src_t) * D + d]);
                            }
                        }
                        cy[static_cast<size_t>(t) * D + d] = static_cast<float>(acc * bcx[static_cast<size_t>(t) * 3 * D + D + d]);
                    }
                }
                mix = ref_linear(cy, T3, D, l.conv_out, D);
            }
            for (size_t i = 0; i < x.size(); ++i) x[i] += mix[i];

            auto hn = ref_rmsnorm(x, T3, D, l.ffn_norm, eps);
            auto a1 = ref_linear(hn, T3, D, l.w1, I);
            auto a3 = ref_linear(hn, T3, D, l.w3, I);
            for (size_t i = 0; i < a1.size(); ++i) {
                const float s = a1[i] / (1.0f + std::exp(-a1[i]));
                a1[i] = s * a3[i];
            }
            auto ffn_out = ref_linear(a1, T3, I, l.w2, D);
            for (size_t i = 0; i < x.size(); ++i) x[i] += ffn_out[i];
        }
        x = ref_rmsnorm(x, T3, D, w_final, eps);
        auto x_ln = ref_layernorm(x, T3, D, p_ln_w, p_ln_b, eps);
        auto p1 = ref_linear(x_ln, T3, D, ol1_w, text_D, &p_l1_b);
        for (float& v : p1) v = flm::lfm3::exact_gelu_f32(v);
        return ref_linear(p1, T3, text_D, ol2_w, text_D, &p_l2_b);
    };
    const auto x_ds_ref = ref_linear(flat, T3, flat_dim, w_lout, D, &b_lout);
    const auto ref_out = run_aud_tail_oracle(x_ds_ref, rlayers, p_l1_w, p_l2_w);

    // Run Lfm3AudioEncoder in BF16 and Q4_0 modes
    for (bool use_q4 : {false, true}) {
        flm::lfm3::Lfm3AudioEncoder enc;
        enc.cfg.num_mel_bins = M0;
        enc.cfg.conv_channels = C;
        enc.cfg.hidden_size = D;
        enc.cfg.intermediate_size = I;
        enc.cfg.num_hidden_layers = 2;
        enc.cfg.num_attention_heads = nh;
        enc.cfg.num_key_value_heads = nkv;
        enc.cfg.conv_kernel_size = K;
        enc.cfg.sliding_window = swa;
        enc.cfg.norm_eps = eps;
        enc.cfg.rope_theta = theta;
        enc.cfg.is_attention_layer = {false, true};
        enc.cfg.text_hidden_size = text_D;
        enc.cfg.projector_layer_norm_eps = eps;

        enc.ds_conv_in_w = to_bf16_vec(w_cin);
        enc.ds_conv_in_b = to_bf16_vec(b_cin);
        enc.ds_conv_mid_w = to_bf16_vec(w_cmid);
        enc.ds_conv_mid_b = to_bf16_vec(b_cmid);
        enc.ds_lin_mid_w = to_bf16_vec(w_lmid);
        enc.ds_lin_mid_b = to_bf16_vec(b_lmid);
        enc.ds_conv_end_w = to_bf16_vec(w_cend);
        enc.ds_conv_end_b = to_bf16_vec(b_cend);
        enc.ds_lin_end_w = to_bf16_vec(w_lend);
        enc.ds_lin_end_b = to_bf16_vec(b_lend);
        enc.ds_lin_out_w.set_bf16(D, flat_dim, to_bf16_vec(w_lout));
        enc.ds_lin_out_b = to_bf16_vec(b_lout);

        enc.layers.resize(2);
        for (int li = 0; li < 2; ++li) {
            const auto& rl = rlayers[static_cast<size_t>(li)];
            auto& lw = enc.layers[static_cast<size_t>(li)];
            lw.is_attention = rl.is_attn;
            lw.operator_norm = to_bf16_vec(rl.op_norm);
            lw.ffn_norm = to_bf16_vec(rl.ffn_norm);
            set_flex_from_fp32(lw.w1, I, D, rl.w1, use_q4);
            set_flex_from_fp32(lw.w3, I, D, rl.w3, use_q4);
            set_flex_from_fp32(lw.w2, D, I, rl.w2, use_q4);
            if (rl.is_attn) {
                set_flex_from_fp32(lw.q_proj, D, D, rl.q_w, use_q4);
                set_flex_from_fp32(lw.k_proj, DK, D, rl.k_w, use_q4);
                set_flex_from_fp32(lw.v_proj, DK, D, rl.v_w, use_q4);
                set_flex_from_fp32(lw.out_proj, D, D, rl.o_w, use_q4);
                lw.q_layernorm = to_bf16_vec(rl.q_norm);
                lw.k_layernorm = to_bf16_vec(rl.k_norm);
            } else {
                set_flex_from_fp32(lw.conv_in, 3 * D, D, rl.conv_in, use_q4);
                set_flex_from_fp32(lw.conv_out, D, D, rl.conv_out, use_q4);
                lw.conv_taps = to_bf16_vec(rl.conv_taps);
            }
        }
        enc.final_norm = to_bf16_vec(w_final);
        enc.proj_ln_weight = to_bf16_vec(p_ln_w);
        enc.proj_ln_bias = to_bf16_vec(p_ln_b);
        set_flex_from_fp32(enc.proj_linear_1, text_D, D, p_l1_w, use_q4);
        enc.proj_linear_1_bias = to_bf16_vec(p_l1_b);
        set_flex_from_fp32(enc.proj_linear_2, text_D, text_D, p_l2_w, use_q4);
        enc.proj_linear_2_bias = to_bf16_vec(p_l2_b);
        enc.loaded = true;

        int q4_calls = 0, bf16_calls = 0;
        flm::lfm3::Q4LinearFn q4_fn = [&](uint16_t* y, int ldy, const flm::q4nx::qmat& W,
                                          const uint16_t* xin, int ldx, int n, const char*) {
            ++q4_calls;
            flm::q4nx::matmul(y, ldy, W, xin, ldx, n);
        };
        flm::lfm3::Bf16LinearFn bf16_fn = [&](uint16_t* y, int ldy, const uint16_t* W, int out_d, int in_d,
                                              const uint16_t* xin, int ldx, int n, const char*) {
            ++bf16_calls;
            flm::q4nx::dense_bf16_matmul(y, ldy, W, in_d, xin, ldx, n, in_d, out_d);
        };

        const auto out_bf = enc.encode_audio(clip, q4_fn, bf16_fn);
        REQUIRE(out_bf.size() == static_cast<size_t>(T3) * text_D);
        const auto out_f = from_bf16_vec(out_bf);
        const double cos = cosine_sim(ref_out.data(), out_f.data(), ref_out.size());
        std::cout << "  audio encoder (" << (use_q4 ? "Q4_0" : "BF16") << ") cosine=" << cos
                  << " (q4_calls=" << q4_calls << " bf16_calls=" << bf16_calls << ")\n";
        if (use_q4) {
            REQUIRE(q4_calls == 14);
            REQUIRE(bf16_calls == 3); // ds_mid, ds_end, ds_out
            auto dq_layers = rlayers;
            for (int li = 0; li < 2; ++li) {
                auto& dl = dq_layers[static_cast<size_t>(li)];
                const auto& lw = enc.layers[static_cast<size_t>(li)];
                dl.w1 = dequant_flex_to_fp32(lw.w1);
                dl.w3 = dequant_flex_to_fp32(lw.w3);
                dl.w2 = dequant_flex_to_fp32(lw.w2);
                if (dl.is_attn) {
                    dl.q_w = dequant_flex_to_fp32(lw.q_proj);
                    dl.k_w = dequant_flex_to_fp32(lw.k_proj);
                    dl.v_w = dequant_flex_to_fp32(lw.v_proj);
                    dl.o_w = dequant_flex_to_fp32(lw.out_proj);
                } else {
                    dl.conv_in = dequant_flex_to_fp32(lw.conv_in);
                    dl.conv_out = dequant_flex_to_fp32(lw.conv_out);
                }
            }
            const auto dq_ref = run_aud_tail_oracle(x_ds_ref, dq_layers,
                                                    dequant_flex_to_fp32(enc.proj_linear_1),
                                                    dequant_flex_to_fp32(enc.proj_linear_2));
            const double cos_dq = cosine_sim(dq_ref.data(), out_f.data(), dq_ref.size());
            std::cout << "  audio encoder (Q4_0 vs dequantized FP32 oracle) cosine=" << cos_dq << "\n";
            REQUIRE(cos_dq >= 0.9995);
            REQUIRE(cos >= 0.940);
        } else {
            REQUIRE(q4_calls == 0);
            REQUIRE(bf16_calls == 17);
            REQUIRE(cos >= 0.9995);
        }

        // Direct causal sliding-window boundary check on causal_swa_gqa
        if (!use_q4) {
            const int T_swa = 6;
            const auto q_s = to_bf16_vec(rand_vec(static_cast<size_t>(T_swa) * D, 0.3f, rng));
            auto k_s = to_bf16_vec(rand_vec(static_cast<size_t>(T_swa) * DK, 0.3f, rng));
            auto v_s = to_bf16_vec(rand_vec(static_cast<size_t>(T_swa) * DK, 0.3f, rng));
            std::vector<uint16_t> o1(static_cast<size_t>(T_swa) * D), o2(static_cast<size_t>(T_swa) * D);
            flm::lfm3::Lfm3AudioEncoder::causal_swa_gqa(o1.data(), q_s.data(), k_s.data(), v_s.data(), T_swa, nh, nkv, DH, /*sliding_window=*/3);
            // Perturb token 0 heavily: tokens 0, 1, 2 must change; tokens 3, 4, 5 MUST be bit-identical!
            for (int d = 0; d < DK; ++d) v_s[static_cast<size_t>(d)] = flm::q4nx::f2bf(flm::q4nx::bf2f(v_s[static_cast<size_t>(d)]) + 5.0f);
            flm::lfm3::Lfm3AudioEncoder::causal_swa_gqa(o2.data(), q_s.data(), k_s.data(), v_s.data(), T_swa, nh, nkv, DH, /*sliding_window=*/3);
            bool t2_changed = false;
            for (int d = 0; d < D; ++d) {
                if (o1[static_cast<size_t>(2) * D + d] != o2[static_cast<size_t>(2) * D + d]) t2_changed = true;
            }
            REQUIRE(t2_changed);
            for (int t = 3; t < T_swa; ++t) {
                for (int d = 0; d < D; ++d) {
                    REQUIRE(o1[static_cast<size_t>(t) * D + d] == o2[static_cast<size_t>(t) * D + d]);
                }
            }
            std::cout << "  audio causal sliding-window boundary check ok\n";

            // Error paths
            auto bad_mel = clip;
            bad_mel.num_mel_bins = 16;
            bool threw = false;
            try { (void)enc.encode_audio(bad_mel, q4_fn, bf16_fn); } catch (const std::runtime_error&) { threw = true; }
            REQUIRE(threw);

            enc.loaded = false;
            threw = false;
            try { (void)enc.encode_audio(clip, q4_fn, bf16_fn); } catch (const std::runtime_error&) { threw = true; }
            REQUIRE(threw);
        }
    }
}

void test_media_preprocessing() {
    // 1. smart_resize bounds & rounding
    {
        auto [h1, w1] = flm::lfm3::lfm3_smart_resize(100, 100, 32, 65536, 1048576);
        REQUIRE(h1 == 256 && w1 == 256);
        REQUIRE(h1 % 32 == 0 && w1 % 32 == 0);

        auto [h2, w2] = flm::lfm3::lfm3_smart_resize(2000, 1000, 32, 65536, 1048576);
        REQUIRE(h2 == 1440 && w2 == 704);
        REQUIRE(static_cast<int64_t>(h2) * w2 <= 1048576);

        bool threw = false;
        try { (void)flm::lfm3::lfm3_smart_resize(10000, 10, 32, 65536, 1048576); }
        catch (const std::invalid_argument&) { threw = true; }
        REQUIRE(threw);
    }

    // 2. lfm3_patchify_chw exact [grid_h/2, grid_w/2, 2, 2, C=3, T=2, 16, 16] layout check on non-square 64x96
    {
        const int H = 64, W = 96, ps = 16, ms = 2, ts = 2;
        std::vector<float> chw(static_cast<size_t>(3) * H * W);
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    // Use exact integer-valued floats <= 256 so BF16 conversion is lossless
                    const float val = static_cast<float>(c * 64 + (y % 8) * 8 + (x % 8)) * 0.25f +
                                      static_cast<float>((y / ps) * 16 + (x / ps));
                    chw[(static_cast<size_t>(c) * H + y) * W + x] = val;
                }
            }
        }
        std::vector<uint16_t> patches;
        int gh = 0, gw = 0, n_soft = 0;
        flm::lfm3::lfm3_patchify_chw(chw.data(), H, W, ps, ms, ts, patches, gh, gw, n_soft);
        REQUIRE(gh == 4 && gw == 6 && n_soft == 6);
        const size_t patch_dim = static_cast<size_t>(3) * ts * ps * ps; // 1536
        REQUIRE(patches.size() == static_cast<size_t>(gh * gw) * patch_dim);

        size_t p = 0;
        for (int bh = 0; bh < gh / ms; ++bh) {
            for (int bw = 0; bw < gw / ms; ++bw) {
                for (int ih = 0; ih < ms; ++ih) {
                    for (int iw = 0; iw < ms; ++iw) {
                        const int r0 = (bh * ms + ih) * ps;
                        const int c0 = (bw * ms + iw) * ps;
                        for (int ch = 0; ch < 3; ++ch) {
                            for (int tp = 0; tp < ts; ++tp) {
                                for (int ph = 0; ph < ps; ++ph) {
                                    for (int pw = 0; pw < ps; ++pw) {
                                        const size_t idx = p * patch_dim +
                                            (((static_cast<size_t>(ch) * ts + tp) * ps + ph) * ps + pw);
                                        const uint16_t want = flm::lfm3::media_f2bf(
                                            chw[(static_cast<size_t>(ch) * H + (r0 + ph)) * W + (c0 + pw)]);
                                        REQUIRE(patches[idx] == want);
                                    }
                                }
                            }
                        }
                        ++p;
                    }
                }
            }
        }
    }

    // 3. Audio padding, frame counts, token counts, and log-mel affine normalization
    {
        REQUIRE(flm::lfm3::lfm3_audio_pad_length(1) == 400);
        REQUIRE(flm::lfm3::lfm3_audio_num_frames(1) == 1);
        REQUIRE(flm::lfm3::lfm3_audio_num_tokens(1) == 1);

        REQUIRE(flm::lfm3::lfm3_audio_pad_length(400) == 400);
        REQUIRE(flm::lfm3::lfm3_audio_num_frames(400) == 1);

        REQUIRE(flm::lfm3::lfm3_audio_pad_length(401) == 560);
        REQUIRE(flm::lfm3::lfm3_audio_num_frames(401) == 2);
        REQUIRE(flm::lfm3::lfm3_audio_num_tokens(2) == 1);

        REQUIRE(flm::lfm3::lfm3_audio_pad_length(16000) == 16080);
        REQUIRE(flm::lfm3::lfm3_audio_num_frames(16000) == 99);
        REQUIRE(flm::lfm3::lfm3_audio_num_tokens(99) == 13);

        // [T=2, M=3] -> [M=3, T=2]
        const float mel_t[6] = {
            0.0f, 1e-15f, 1.0f,
            1e-4f, 100.0f, 1e-12f
        };
        std::vector<float> out;
        flm::lfm3::lfm3_finalize_log_mel_transposed(mel_t, 2, 3, -12.0f, 4.0f, 4.0f, out);
        REQUIRE(out.size() == 6);
        REQUIRE(std::fabs(out[0 * 2 + 0] - (-2.0f)) < 1e-5f); // m=0, t=0: 0 -> floor -12 -> (-12+4)/4 = -2
        REQUIRE(std::fabs(out[0 * 2 + 1] - 0.0f) < 1e-5f);    // m=0, t=1: 1e-4 -> -4 -> 0
        REQUIRE(std::fabs(out[1 * 2 + 0] - (-2.0f)) < 1e-5f); // m=1, t=0: 1e-15 -> floor -12 -> -2
        REQUIRE(std::fabs(out[1 * 2 + 1] - 1.5f) < 1e-5f);    // m=1, t=1: 100 -> 2 -> (2+4)/4 = 1.5
        REQUIRE(std::fabs(out[2 * 2 + 0] - 1.0f) < 1e-5f);    // m=2, t=0: 1 -> 0 -> 1.0
        REQUIRE(std::fabs(out[2 * 2 + 1] - (-2.0f)) < 1e-5f); // m=2, t=1: 1e-12 -> -12 -> -2
    }

    // 4. Placeholder token expansion + mismatch error checks
    {
        const std::vector<int> raw = {1, 125009, 125030, 125010, 5, 125031, 125009, 125030, 125010, 9};
        const auto exp = flm::lfm3::lfm3_expand_media_tokens(raw, 125030, {3, 2}, 125031, {4});
        const std::vector<int> want = {
            1, 125009, 125030, 125030, 125030, 125010,
            5, 125031, 125031, 125031, 125031,
            125009, 125030, 125030, 125010, 9
        };
        REQUIRE(exp == want);

        bool threw = false;
        try { (void)flm::lfm3::lfm3_expand_media_tokens(raw, 125030, {3}, 125031, {4}); }
        catch (const std::runtime_error&) { threw = true; }
        REQUIRE(threw);

        threw = false;
        try { (void)flm::lfm3::lfm3_expand_media_tokens(raw, 125030, {3, 2, 1}, 125031, {4}); }
        catch (const std::runtime_error&) { threw = true; }
        REQUIRE(threw);

        threw = false;
        try { (void)flm::lfm3::lfm3_expand_media_tokens(raw, 125030, {-1, 2}, 125031, {4}); }
        catch (const std::invalid_argument&) { threw = true; }
        REQUIRE(threw);

        threw = false;
        try { (void)flm::lfm3::lfm3_expand_media_tokens(raw, 125030, {3, 2}, 125031, {-2}); }
        catch (const std::invalid_argument&) { threw = true; }
        REQUIRE(threw);
    }

    // 5. Dimension-aware media content hashing (transposed solid images must not collide)
    {
        const std::vector<uint16_t> solid_patches(16 * 32 * 8, 0x3f80u);
        const uint64_t h_land = flm::lfm3::lfm3_media_content_hash(
            0xcbf29ce484222325ull, 16, 32, solid_patches.data(), solid_patches.size() * sizeof(uint16_t));
        const uint64_t h_land2 = flm::lfm3::lfm3_media_content_hash(
            0xcbf29ce484222325ull, 16, 32, solid_patches.data(), solid_patches.size() * sizeof(uint16_t));
        const uint64_t h_port = flm::lfm3::lfm3_media_content_hash(
            0xcbf29ce484222325ull, 32, 16, solid_patches.data(), solid_patches.size() * sizeof(uint16_t));
        const uint64_t h_aud_domain = flm::lfm3::lfm3_media_content_hash(
            0x84222325cbf29ce4ull, 16, 32, solid_patches.data(), solid_patches.size() * sizeof(uint16_t));
        const uint64_t h_empty = flm::lfm3::lfm3_media_content_hash(0xcbf29ce484222325ull, 0, 0, nullptr, 0);
        REQUIRE(h_land != 0 && h_port != 0 && h_aud_domain != 0 && h_empty != 0);
        REQUIRE(h_land == h_land2);
        REQUIRE(h_land != h_port);
        REQUIRE(h_land != h_aud_domain);
    }

    std::cout << "  media preprocessing (smart_resize, patchify, audio mel, token expand, content hash) ok\n";
}

void test_multimodal_encoder_bounds_and_safety() {
    using namespace flm::lfm3;

    // 1. FlexWeight::set_q4nx must validate dims & byte count BEFORE reading blocks,
    //    and preserve prior valid state on failure (strong exception safety).
    {
        FlexWeight fw;
        fw.set_bf16(2, 2, {0x3F80u, 0x3F80u, 0x3F80u, 0x3F80u});
        bool threw = false;
        try {
            // Severely truncated buffer (16 bytes vs 5120 bytes required for 32x256).
            // Before fix, detect_q4_signed() read 5120 bytes past heap buffer end!
            fw.set_q4nx(32, 256, std::vector<uint8_t>(16, 0xAB), true);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw);
        REQUIRE(!fw.is_q4nx && fw.rows == 2 && fw.cols == 2 && fw.bf16_storage.size() == 4);

        threw = false;
        try {
            fw.set_q4nx(-32, 256, std::vector<uint8_t>(5120, 0), true);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw);

        threw = false;
        try {
            fw.set_bf16(-2, -2, {1, 2, 3, 4});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw);
    }

    // 2. Vision encoder must reject spatial_merge_size <= 0 and overflowing grid_h * grid_w cleanly.
    {
        Lfm3VisionEncoder vis;
        vis.loaded = true;
        vis.cfg.spatial_merge_size = 0;
        VisionImageInput img;
        img.grid_h = 2;
        img.grid_w = 2;
        bool threw = false;
        try {
            (void)vis.encode_image(img, {}, {});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw);

        vis.cfg.spatial_merge_size = 2;
        img.grid_h = 65536;
        img.grid_w = 65536;
        img.patches.clear();
        threw = false;
        try {
            (void)vis.encode_image(img, {}, {});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw);

        uint16_t dummy[4] = {0x3F80u, 0, 0, 0};
        layer_norm_vec(dummy, dummy, dummy, nullptr, 0, 1e-5f);
        REQUIRE(dummy[0] == 0x3F80u);
    }

    // 3. Audio encoder causal_swa_gqa must reject nh < nkv instead of dividing by zero;
    //    run_downsampler must reject M0 % 8 != 0 instead of OOB projection reads.
    {
        uint16_t dummy[8] = {};
        Lfm3AudioEncoder::causal_swa_gqa(dummy, dummy, dummy, dummy, 1, 2, 4, 4, 8);
        Lfm3AudioEncoder aud;
        aud.loaded = true;
        aud.cfg.num_mel_bins = 10;
        aud.cfg.conv_channels = 4;
        aud.cfg.hidden_size = 8;
        aud.ds_lin_out_w.rows = 8;
        aud.ds_lin_out_w.cols = 4; // (10/8)*4 = 4 != ((10+7)/8)*4 = 8
        bool threw = false;
        try {
            std::vector<float> mel(10 * 8, 0.0f);
            (void)aud.run_downsampler(mel.data(), 10, 8, {}, {});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw);
    }

    // 4. Audio/vision config parsers and compute_lfm2_ffn_dim must reject zero heads,
    //    negative layer counts, non-string layer_types, and huge/non-finite FFN multipliers without UB.
    {
        for (double bad_mult : {1e30, std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::quiet_NaN(), -1.0}) {
            nlohmann::json lc = {
                {"intermediate_size", 2560},
                {"block_auto_adjust_ff_dim", true},
                {"block_ffn_dim_multiplier", bad_mult},
                {"block_multiple_of", 256},
            };
            bool threw = false;
            try {
                (void)Lfm3AudioEncoder::compute_lfm2_ffn_dim(lc);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            REQUIRE(threw);
        }

        Lfm3VisionEncoder vis;
        for (const nlohmann::json& bad_vis : {
                 nlohmann::json{{"vision_config", {{"hidden_size", 512}, {"num_attention_heads", 0}}}},
                 nlohmann::json{{"vision_config", {{"num_hidden_layers", -1}}}},
                 nlohmann::json{{"vision_config", {{"layer_types", {123}}}}},
                 nlohmann::json{{"vision_config", {{"conv_kernel_size", 0}}}},
             }) {
            bool threw = false;
            try {
                vis.parse_config(bad_vis, 2048);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            REQUIRE(threw);
        }

        Lfm3AudioEncoder aud;
        for (const nlohmann::json& bad_aud : {
                 nlohmann::json{{"audio_encoder_config", {{"num_mel_bins", 10}}}},
                 nlohmann::json{{"audio_encoder_config", {{"text_config", {{"num_attention_heads", 0}}}}}},
                 nlohmann::json{{"audio_encoder_config", {{"text_config", {{"num_hidden_layers", -2}}}}}},
                 nlohmann::json{{"audio_encoder_config", {{"text_config", {{"layer_types", {42}}}}}}},
             }) {
            bool threw = false;
            try {
                aud.parse_config(bad_aud, 2048);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            REQUIRE(threw);
        }
    }

    std::cout << "  multimodal encoder bounds & strong exception safety ok\n";
}

void test_converter_and_media_hardening() {
    using namespace flm::lfm3;

    // 1. quantize_matrix_q4nx must handle NaN / Inf / extreme range without float-to-int UB.
    {
        std::vector<float> extreme(32 * 256, 0.0f);
        extreme[0] = std::numeric_limits<float>::quiet_NaN();
        extreme[1] = std::numeric_limits<float>::infinity();
        extreme[2] = -std::numeric_limits<float>::infinity();
        extreme[3] = std::numeric_limits<float>::max();
        extreme[4] = -std::numeric_limits<float>::max();
        extreme[5] = 1.5f;
        std::vector<uint8_t> dst;
        quantize_matrix_q4nx(extreme.data(), 32, 256, true, dst);
        REQUIRE(dst.size() == kQ4nxBlockBytes);
        quantize_matrix_q4nx(extreme.data(), 32, 256, false, dst);
        REQUIRE(dst.size() == kQ4nxBlockBytes);
        // Q4_1 quantization of +/-FLT_MAX (FP32 and BF16) must keep every dequantized value finite.
        {
            flm::q4nx::qmat qw{dst.data(), 32, 256, false, 1, 0, 0};
            std::vector<uint16_t> deq(32 * 256, 0);
            flm::q4nx::dequant_submatrix_bf16(deq.data(), qw, 0, 0, 32, 256, 256);
            for (uint16_t b : deq) {
                REQUIRE((b & 0x7F80u) != 0x7F80u);
            }
            std::vector<uint16_t> extreme_bf(32 * 256, 0);
            extreme_bf[0] = 0x7FC0u; // NaN
            extreme_bf[1] = 0x7F80u; // +Inf
            extreme_bf[2] = 0xFF80u; // -Inf
            extreme_bf[3] = 0x7F7Fu; // max finite BF16
            extreme_bf[4] = 0xFF7Fu; // -max finite BF16
            quantize_bf16_matrix_q4nx(extreme_bf.data(), 32, 256, false, dst);
            flm::q4nx::qmat qw_bf{dst.data(), 32, 256, false, 1, 0, 0};
            flm::q4nx::dequant_submatrix_bf16(deq.data(), qw_bf, 0, 0, 32, 256, 256);
            for (uint16_t b : deq) {
                REQUIRE((b & 0x7F80u) != 0x7F80u);
            }
        }

        bool threw = false;
        try {
            quantize_matrix_q4nx(nullptr, 32, 256, true, dst);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw);
    }

    // 2. Malformed safetensors with huge data_offsets (1 TB on a tiny file) must fail fast
    //    during planning without OOM and without leaving any .tmp.* files behind.
    {
        namespace fs = std::filesystem;
        const fs::path tmp_dir = fs::temp_directory_path() / "flm_test_lfm3_malformed_st";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir, ec);
        const fs::path in_st = tmp_dir / "bad.safetensors";
        const fs::path out_q4 = tmp_dir / "out.q4nx";

        nlohmann::json hdr;
        hdr["model.embed_tokens.weight"] = {
            {"dtype", "BF16"},
            {"shape", {32, 256}},
            {"data_offsets", {0ull, 1000000000000ull}},
        };
        const std::string hdr_str = hdr.dump();
        const uint64_t hdr_len = hdr_str.size();
        {
            std::ofstream ofs(in_st, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
            ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
        }

        bool threw = false;
        try {
            (void)convert_safetensors_to_q4nx(in_st.string(), out_q4.string());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw);
        REQUIRE(!fs::exists(out_q4));
        for (const auto& entry : fs::directory_iterator(tmp_dir)) {
            REQUIRE(entry.path().filename().string().find(".tmp.") == std::string::npos);
        }

        // Float/negative shape dimensions and negative data_offsets must be rejected cleanly with std::runtime_error.
        for (const nlohmann::json& bad_hdr : {
                 nlohmann::json{{"model.embed_tokens.weight", {{"dtype", "BF16"}, {"shape", {32.5, 256}}, {"data_offsets", {0, 32 * 256 * 2}}}}},
                 nlohmann::json{{"model.embed_tokens.weight", {{"dtype", "BF16"}, {"shape", {-1, 256}}, {"data_offsets", {0, 32 * 256 * 2}}}}},
                 nlohmann::json{{"model.embed_tokens.weight", {{"dtype", "BF16"}, {"shape", {32, 256}}, {"data_offsets", {-8, 16}}}}},
                 nlohmann::json{{"model.embed_tokens.weight", {{"dtype", 42}, {"shape", {32, 256}}, {"data_offsets", {0, 32 * 256 * 2}}}}},
             }) {
            const std::string bh = bad_hdr.dump();
            const uint64_t blen = bh.size();
            {
                std::ofstream ofs(in_st, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(&blen), sizeof(blen));
                ofs.write(bh.data(), static_cast<std::streamsize>(blen));
                std::vector<char> pad(32 * 256 * 2, 0);
                ofs.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            }
            bool bad_threw = false;
            try {
                (void)convert_safetensors_to_q4nx(in_st.string(), out_q4.string());
            } catch (const std::runtime_error&) {
                bad_threw = true;
            }
            REQUIRE(bad_threw);
            REQUIRE(!fs::exists(out_q4));
        }
        fs::remove_all(tmp_dir, ec);
    }

    // 3. Media preprocessing overflow / SIGFPE / NaN / null-data guards.
    {
        const auto [rh, rw] = lfm3_smart_resize(std::numeric_limits<int>::max(),
                                                std::numeric_limits<int>::max(),
                                                32, 65536, 1048576);
        REQUIRE(rh > 0 && rw > 0 && (rh % 32) == 0 && (rw % 32) == 0);
        REQUIRE(static_cast<int64_t>(rh) * rw <= 1048576);

        float dummy_img[12] = {};
        std::vector<uint16_t> patches;
        int gh = 0, gw = 0, ntok = 0;
        bool threw = false;
        try {
            lfm3_patchify_chw(dummy_img, 64, 64, 65536, 65536, 2, patches, gh, gw, ntok);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw);

        // Overflow in mh_blocks * mw_blocks (soft token count) must throw std::invalid_argument.
        threw = false;
        try {
            lfm3_patchify_chw(dummy_img, 1048576, 1048576, 1, 1, 1, patches, gh, gw, ntok);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw);

        threw = false;
        try {
            (void)lfm3_audio_pad_length(1000, 400, 0);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw);

        threw = false;
        try {
            (void)lfm3_audio_num_frames(1000, 400, 0);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw);

        REQUIRE(lfm3_audio_num_tokens(std::numeric_limits<int>::max(), 8) == 268435456);

        std::vector<float> mel_out;
        float dummy_mel[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        threw = false;
        try {
            lfm3_finalize_log_mel_transposed(dummy_mel, 2, 2, -12.0f, 4.0f,
                                             std::numeric_limits<float>::quiet_NaN(), mel_out);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw);

        threw = false;
        try {
            (void)lfm3_media_content_hash(0xcbf29ce484222325ull, 1, 1, nullptr, 16);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw);
    }

    std::cout << "  converter & media preprocessing hardening ok\n";
}

void test_input_audio_extract() {
    using ojson = nlohmann::ordered_json;
    std::vector<ojson> merged;
    std::string err;

    REQUIRE(!flm::server::extract_input_audio_base64(ojson::object(), merged, err));
    REQUIRE(err.find("must be an object") != std::string::npos);

    err.clear();
    REQUIRE(!flm::server::extract_input_audio_base64(ojson::array(), merged, err));
    REQUIRE(err.find("must be an object") != std::string::npos);

    err.clear();
    REQUIRE(!flm::server::extract_input_audio_base64(ojson{{"input_audio", "not-an-object"}}, merged, err));
    REQUIRE(err.find("must be an object") != std::string::npos);

    err.clear();
    REQUIRE(!flm::server::extract_input_audio_base64(ojson{{"input_audio", ojson::object()}}, merged, err));
    REQUIRE(err.find("input_audio.data") != std::string::npos);

    err.clear();
    REQUIRE(!flm::server::extract_input_audio_base64(ojson{{"input_audio", {{"data", 123}}}}, merged, err));
    REQUIRE(err.find("input_audio.data") != std::string::npos);

    err.clear();
    REQUIRE(flm::server::extract_input_audio_base64(ojson{{"input_audio", {{"data", ""}}}}, merged, err));
    REQUIRE(merged.empty());

    REQUIRE(flm::server::extract_input_audio_base64(ojson{{"input_audio", {{"data", "UklGRg=="}}}}, merged, err));
    REQUIRE(merged.size() == 1);
    REQUIRE(merged[0] == "UklGRg==");

    std::cout << "  input_audio_extract schema validation ok\n";
}

void test_tool_image_cache_key_binding() {
    using ojson = nlohmann::ordered_json;
    const std::vector<uint16_t> pixels(64, 0x3F80u);
    const uint64_t raw_hash = flm::lfm3::lfm3_media_content_hash(
        0xcbf29ce484222325ull, 4, 4, pixels.data(), pixels.size() * sizeof(uint16_t));
    REQUIRE(raw_hash != 0);

    // User image at index 0 stays unbound; tool images at index 1..2 bind to call ID and ordered content.
    flm::chat::ToolImageCacheKeys keys_a;
    const ojson tool_a = {
        {"role", "tool"},
        {"tool_call_id", "call_1"},
        {"content", ojson::array({
            {{"type", "text"}, {"text", "Before"}},
            {{"type", "image"}},
            {{"type", "text"}, {"text", "After"}}
        })},
        {"images", ojson::array({"data:image/png;base64,AAA"})}
    };
    keys_a.record(tool_a, 1, 2);
    REQUIRE(keys_a.bind(0, raw_hash) == raw_hash);
    const uint64_t bound_a = keys_a.bind(1, raw_hash);
    REQUIRE(bound_a != 0);
    REQUIRE(bound_a != raw_hash);

    // Distinct tool_call_id with identical image pixels produces a distinct cache key.
    flm::chat::ToolImageCacheKeys keys_b;
    ojson tool_b = tool_a;
    tool_b["tool_call_id"] = "call_2";
    keys_b.record(tool_b, 1, 2);
    REQUIRE(keys_b.bind(1, raw_hash) != bound_a);

    // Distinct trailing text with identical call_id and pixels also produces a distinct cache key.
    flm::chat::ToolImageCacheKeys keys_c;
    ojson tool_c = tool_a;
    tool_c["content"][2]["text"] = "After2";
    keys_c.record(tool_c, 1, 2);
    REQUIRE(keys_c.bind(1, raw_hash) != bound_a);

    // Verify Lfm3AudioEncoder::transpose_c9_to_9c exact indexing.
    const int C = 32;
    std::vector<uint16_t> w_c9(static_cast<size_t>(C) * 9);
    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < 9; ++k) {
            w_c9[static_cast<size_t>(c) * 9 + k] = static_cast<uint16_t>(c * 16 + k);
        }
    }
    const auto w_9c = flm::lfm3::Lfm3AudioEncoder::transpose_c9_to_9c(w_c9, C);
    REQUIRE(w_9c.size() == w_c9.size());
    for (int k = 0; k < 9; ++k) {
        for (int c = 0; c < C; ++c) {
            REQUIRE(w_9c[static_cast<size_t>(k) * C + c] == static_cast<uint16_t>(c * 16 + k));
        }
    }

    std::cout << "  tool_image_cache_key_binding & audio 9xC transpose ok\n";
}

}  // namespace

int main() {
    std::cout << "Running LFM3 multimodal tests...\n";
    test_q4nx_quantize_dequant_roundtrip();
    test_omni_and_audio_schema_conversion();
    test_payload_mirror_identical();
    test_vision_encoder_vs_fp32_oracle();
    test_audio_encoder_vs_fp32_oracle();
    test_multimodal_encoder_bounds_and_safety();
    test_converter_and_media_hardening();
    test_media_preprocessing();
    test_input_audio_extract();
    test_tool_image_cache_key_binding();
    std::cout << "All LFM3 multimodal tests passed!\n";
    return 0;
}
