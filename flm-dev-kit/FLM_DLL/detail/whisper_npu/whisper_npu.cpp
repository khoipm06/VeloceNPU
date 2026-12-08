// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include "whisper_npu_detail.hpp"
#include "whisper_prof.hpp"

whisper_npu::Impl::Impl(Whisper_Config config, npu_xclbin_manager *npu_instance, int MAX_L)
    : config(config), npu(npu_instance){
    current_context_length = 0;
    this->MAX_L = 448;
    this->is_aie2 = (npu_instance == nullptr || npu_instance->get_device_gen() == npu_device::device_npu1);
    if (this->is_aie2) {
        const char* wd = std::getenv("FLM_AIE2_WHISPER_DECODE");
        const bool enable_decode_npu = (wd && std::atoi(wd) != 0);
        this->aie2_runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
        this->aie2_runner->init(
            npu_instance, config.exec_path, "whisper",
            /*default_prefill_min=*/128, /*max_k=*/5120, /*max_n=*/5120,
            "decoder: AIE2 (NPU1) using fused AVX-512 Q4NX host decode (set FLM_AIE2_WHISPER_DECODE=1 for NPU decode)",
            enable_decode_npu, /*force_host_prefill=*/false, /*force_profile=*/false, /*force_verify=*/false,
            /*max_gemm_overlays_override=*/1, /*prefer_large_gemm=*/true);
    }
    this->encoder = std::make_unique<WhisperEncoder>(config, npu_instance, this->aie2_runner.get());
    this->decoder = std::make_unique<WhisperDecoder>(config, npu_instance, this->aie2_runner.get());
    this->lm_head = std::make_unique<WhisperLMHead>(config, npu_instance, this->aie2_runner.get());

    this->final_layer_norm_weights = buffer<bf16>(WHISPER_D);
    this->final_layer_norm_biases = buffer<bf16>(WHISPER_D);
}

void whisper_npu::Impl::load_weights(Q4NX& q4nx){
    if (this->is_aie2) {
        flm::q4nx::MappedQ4nxReader reader;
        const bool use_mmap = reader.open(utils::path_join(config.model_path, "model.q4nx"));
        const flm::q4nx::MappedQ4nxReader* mapped = use_mmap ? &reader : nullptr;
        this->encoder->load_weights(q4nx, mapped);
        this->decoder->load_weights(q4nx, mapped);
        this->lm_head->load_weights(q4nx, mapped);
        auto load_bf16 = [&](buffer<bf16>& dst, const std::string& name) {
            if (mapped) {
                if (const auto* s = mapped->view(name);
                    s && s->dtype == "BF16" && s->byte_size == dst.size() * sizeof(bf16)) {
                    std::memcpy(dst.data(), s->data, s->byte_size);
                    return;
                }
            }
            q4nx.load_weights(dst, name);
        };
        load_bf16(this->final_layer_norm_weights, "model.decoder.layer_norm.weight");
        load_bf16(this->final_layer_norm_biases, "model.decoder.layer_norm.bias");
        this->clear_context();
        return;
    }
    this->encoder->load_weights(q4nx);
    this->decoder->load_weights(q4nx);
    this->lm_head->load_weights(q4nx);

    q4nx.load_weights(this->final_layer_norm_weights, "model.decoder.layer_norm.weight");
    q4nx.load_weights(this->final_layer_norm_biases, "model.decoder.layer_norm.bias");

    this->clear_context();
}

void whisper_npu::Impl::set_context_length(int L){
    this->current_context_length = L;
}

buffer<bf16> whisper_npu::Impl::encode_audio(buffer<bf16>& mel_feature){
    // static int count = 0;
    buffer<bf16> kv_cache = this->encoder->forward(mel_feature);
    // write kv_cache to file
    this->decoder->load_cross_attn_kv_cache(kv_cache);
    PROF_LAP("kv_load");
    PROF_REPORT("encoder");
    return kv_cache;
}
buffer<bf16> whisper_npu::Impl::decode_audio(int ids){
    buffer<bf16> output = this->decoder->forward(ids);

    this->decoder->final_layernorm(this->lm_head->lm_head_x, this->final_layer_norm_weights, this->final_layer_norm_biases);
    if (!this->is_aie2) {
        this->lm_head->lm_head_x.sync_to_device();
    }

    this->lm_head->execute();

    buffer<bf16> result = this->lm_head->wait();

    current_context_length += 1;
    return result;
}

buffer<bf16> whisper_npu::Impl::get_logits(buffer<bf16>& x){
    this->lm_head->execute();
    return this->lm_head->wait();
}

void whisper_npu::Impl::clear_context(){
    this->set_context_length(0);
    this->decoder->set_context_length(0);
}

int whisper_npu::Impl::get_current_context_length(){
    return this->current_context_length;
}

///@brief destructor of whisper_npu
whisper_npu::Impl::~Impl() = default;
/*
whisper_npu::Impl::~Impl(){
    for (int i = 0; i < config.get("num_hidden_layers"); i++){
        this->kv_caches[i].free();
        this->proj_weights[i].free();
        this->rms_weights[i].free();
    }
    this->kv_caches.clear();
    this->rms_weights.clear();
    this->proj_weights.clear();
    this->rope_weights.release();
    this->weights_p0.release();
    this->weights_p1.release();
    this->x.release();
    this->lm_head.reset();
}
*/
namespace {
std::mutex g_whisper_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_whisper_live_flushers;
}

// ===============================================
// Externals for whisper_npu
// ===============================================
whisper_npu::whisper_npu(Whisper_Config config, npu_xclbin_manager *npu_instance, int MAX_L){
    this->_impl = new Impl(config, npu_instance, MAX_L);
    std::lock_guard<std::mutex> lock(g_whisper_live_mtx);
    g_whisper_live_flushers[this] = [impl = this->_impl]() {
        if (impl && impl->aie2_runner) {
            impl->aie2_runner->flush_profile();
        }
    };
}

buffer<bf16> whisper_npu::encode_audio(buffer<bf16>& mel_feature){
    return this->_impl->encode_audio(mel_feature);
}

buffer<bf16> whisper_npu::decode_audio(int ids){
    return this->_impl->decode_audio(ids);
}

void whisper_npu::load_weights(Q4NX& q4nx){
    this->_impl->load_weights(q4nx);
}

void whisper_npu::clear_context(){
    this->_impl->clear_context();
}

int whisper_npu::get_current_context_length(){
    return this->_impl->get_current_context_length();
}

extern "C" FLM_AIE2_EXPORT void whisper_npu_flush_profile(void* engine){
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_whisper_live_mtx);
    auto it = g_whisper_live_flushers.find(engine);
    if (it != g_whisper_live_flushers.end() && it->second) {
        it->second();
    }
}

whisper_npu::~whisper_npu(){
    {
        std::lock_guard<std::mutex> lock(g_whisper_live_mtx);
        g_whisper_live_flushers.erase(this);
    }
    delete this->_impl;
}
