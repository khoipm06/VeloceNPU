// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __QWEN3_NPU_DETAIL_HPP__
#define __QWEN3_NPU_DETAIL_HPP__
#include "models/qwen3/qwen3_npu.hpp"
#include "qwen3_model_def.hpp"
#include "qwen3_prefill.hpp"
#include "modules/aie2_q4nx_host.hpp"
#include "utils/kv_rows_state.hpp"

struct qwen3_npu::Impl{

    static constexpr int LC = 16;
    /// @brief  initialize the qwen3_npu
    /// @param config
    /// @param npu_instance
    Impl(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L = 4096);
    ~Impl();

    /// @brief forward the qwen3_npu
    buffer<bf16> forward(int ids);
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr);
    buffer<bf16> _prefill_with_mv(std::vector<int>& ids);
    buffer<bf16> _prefill_with_mm(std::vector<int>& ids);

    void set_context_length(int L);
    void load_weights(Q4NX& q4nx);
    void update_max_length(uint32_t MAX_L);
    void clear_context();

    buffer<bf16> get_k_cache(int layer_idx, int idx);
    buffer<bf16> get_v_cache(int layer_idx, int idx);
    buffer<bf16> get_logits(buffer<bf16>& x);

    int get_current_context_length();
    int checkpoint();
    int restore();
    void _allocate_checkpoint_buffers();

    /// @brief saved states (see flm_state_api.h)
    kv_row_layout kv_layout() const;
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);
    bool is_checkpoint_valid;
    int checkpoint_context_length;
    std::vector<buffer<bf16>> kv_checkpoint;

    size_t K03_offset;
    size_t K47_offset;
    size_t V03_offset;
    size_t V47_offset;

    LM_Config config;
    npu_xclbin_manager *npu;

    /// @brief model dimensions, weight descriptors and weight loading
    qwen3_desc desc;
    /// @brief everything the mm-based prefill path needs
    std::unique_ptr<qwen3_prefill_context> pctx;

    void _set_rope_rms_weights(int idx);

    /// @brief decoding path: one xclbin runs a whole layer
    npu_app_manager* layer_app_manager;
    npu_app layer;
    /// @brief writes the per-token RTPs once, ahead of the layer runs
    npu_app set_layer_rtp;
    npu_app lm_head;

    std::unique_ptr<qwen3_npu_sequence> sequence;
    uint32_t MAX_L;

    std::vector<buffer<bf16>> rms_weights;
    /// @brief per layer: the rope cos/sin table, then the q_norm and k_norm rows
    std::vector<buffer<bf16>> rope_rms_weights;
    std::vector<buffer<u8>> proj_weights;
    std::vector<buffer<bf16>> kv_caches;

    buffer<bf16> x;
    std::unique_ptr<Embedding> embedding;

    buffer<bf16> final_rms_weight;
    buffer<bf16> logits;
    buffer<bf16> logits_valid;
    buffer<u8> lm_head_weights;

    flm_rt::runlist layers_run;
    flm_rt::run lm_head_run;
    flm_rt::runlist dequant_all;
    int current_context_length;
    /// @brief highest context length reached since the K/V rows past it were last zero (see kv_rows_zero)
    size_t dirty_rows = 0;

    // AIE2 (NPU1 / Phoenix / Hawk Point) execution path: genuine 16-core AIE2
    // BF16 GEMM prefill with fused AVX-512 Q4NX host decode and host KV cache.
    struct aie2_layer_views {
        flm::q4nx::qmat q_proj;
        flm::q4nx::qmat k_proj;
        flm::q4nx::qmat v_proj;
        flm::q4nx::qmat o_proj;
        flm::q4nx::qmat ffn_up;
        flm::q4nx::qmat ffn_gate;
        flm::q4nx::qmat ffn_down;
    };
    struct aie2_scratch_buffers {
        std::vector<uint16_t> x_buf;
        std::vector<uint16_t> h_buf;
        std::vector<uint16_t> mix_buf;
        std::vector<uint16_t> q;
        std::vector<uint16_t> k;
        std::vector<uint16_t> v;
        std::vector<uint16_t> attn_o;
        std::vector<uint16_t> up_buf;
        std::vector<uint16_t> gate_buf;
        std::vector<uint16_t> last;
    };
    bool is_aie2 = false;
    float aie2_rms_eps = qwen3_desc::rms_eps;
    std::unique_ptr<flm::q4nx::Aie2LinearRunner> aie2_runner;
    std::vector<flm::aie2::Q4MvWeightBo> aie2_proj_bos;
    flm::aie2::Q4MvWeightBo aie2_lm_head_bo;
    flm::q4nx::MappedEmbedding aie2_mapped_embedding;
    std::vector<aie2_layer_views> aie2_layers;
    flm::q4nx::qmat aie2_lm_head;
    aie2_scratch_buffers aie2_scratch;

    void _aie2_build_views();
    buffer<bf16> _aie2_run(const int* ids, int n, bool want_logits);
    buffer<bf16> _aie2_prefill(std::vector<int>& ids);
};

#endif
