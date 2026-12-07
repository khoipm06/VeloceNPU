# Builds the LFM3 engine from flm-dev-kit/FLM_DLL/detail/lfm3_npu,
# replacing the prebuilt lib/<backend>/liblfm3_npu.so when FLM_BUILD_LFM3=ON.

include("${CMAKE_CURRENT_LIST_DIR}/devkit_engine.cmake")
flm_add_devkit_engine(lfm3_npu)
