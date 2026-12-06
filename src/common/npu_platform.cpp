/// \file npu_platform.cpp
/// \brief which NPU generation this host has (aie2 vs aie2p vs dev04)
#include "utils/npu_platform.hpp"

#include <cstdlib>
#include <string>

#if defined(FLM_ENABLE_CORE)
#include "core/corelib_runtime.hpp"
#include "utils/utils.hpp"
#endif

namespace utils {

namespace {

npu_platform detect_device_impl() {
    const char* env_veloce = std::getenv("VELOCE_PLATFORM");
    const char* env_force = std::getenv("FLM_FORCE_PLATFORM");
    std::string_view corelib_arch;
#if defined(FLM_ENABLE_CORE)
    corelib_arch = flm::corelib::CorelibRuntime::NpuArch(get_executable_directory());
#endif
    const std::string pci_id = probe_linux_pci_device_id();
    return resolve_platform(
        env_veloce ? std::string_view(env_veloce) : std::string_view{},
        env_force ? std::string_view(env_force) : std::string_view{},
        corelib_arch,
        pci_id);
}

}  // namespace

npu_platform get_device() {
    static const npu_platform platform = detect_device_impl();
    return platform;
}

}  // namespace utils
