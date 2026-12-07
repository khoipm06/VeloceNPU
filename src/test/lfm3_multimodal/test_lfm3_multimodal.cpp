/// \file test_lfm3_multimodal.cpp
/// \brief CPU unit tests for LFM3 multimodal Q4NX conversion, schema normalization,
///        quantization round-trip fidelity, and atomic packaging.

#include "models/lfm3/lfm3_q4nx_convert.hpp"
#include "modules/aie2_q4nx_host.hpp"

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
    // Second call must be a no-op since model.q4nx now exists.
    REQUIRE(flm::lfm3::ensure_lfm3_q4nx_ready(aud_dir.string()) == false);

    const auto aud_hdr = read_q4nx_header(aud_dir / "model.q4nx", data_base);
    REQUIRE(aud_hdr.contains("model.token_embd.weight"));
    REQUIRE(aud_hdr.contains("lm_head.weight"));
    REQUIRE(aud_hdr.contains("audio_encoder.downsample.conv_in.weight"));
    REQUIRE(aud_hdr.contains("audio_encoder.lfm.layers.0.conv.in_proj.weight"));
    REQUIRE(aud_hdr.contains("audio_projector.layer_norm.weight"));
    REQUIRE(aud_hdr.contains("audio_projector.linear_1.weight"));
    REQUIRE(aud_hdr.contains("audio_projector.linear_2.weight"));

    std::filesystem::remove_all(tmp_dir);
    std::cout << "  omni + legacy audio schema conversion ok\n";
}

}  // namespace

int main() {
    std::cout << "Running LFM3 multimodal converter tests...\n";
    test_q4nx_quantize_dequant_roundtrip();
    test_omni_and_audio_schema_conversion();
    std::cout << "All LFM3 multimodal tests passed!\n";
    return 0;
}
