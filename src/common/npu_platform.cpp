/// \file npu_platform.cpp
/// \brief which NPU generation this host has (aie2 vs aie2p vs dev04)
#include "utils/npu_platform.hpp"

#include <cstdlib>
#include <fstream>
#include <string>

#if defined(FLM_ENABLE_CORE)
#include "core/corelib_runtime.hpp"
#include "utils/utils.hpp"
#endif

namespace utils {

namespace {

std::string probe_linux_pci_device_id() {
#if defined(__linux__)
    for (int i = 0; i < 4; ++i) {
        std::string pci_path = "/sys/class/accel/accel" + std::to_string(i) + "/device/device";
        std::ifstream f(pci_path);
        if (f.is_open()) {
            std::string dev_id;
            f >> dev_id;
            if (platform_from_pci_device_id(dev_id).has_value()) {
                return dev_id;
            }
        }
    }
#endif
    return {};
}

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

npu_platform resolve_platform(std::string_view env_veloce,
                              std::string_view env_force,
                              std::string_view corelib_arch,
                              std::string_view pci_device_id) {
    if (auto parsed = parse_platform(env_veloce); parsed.has_value()) return *parsed;
    if (auto parsed = parse_platform(env_force); parsed.has_value()) return *parsed;
    if (!corelib_arch.empty()) return platform_from_corelib_arch(corelib_arch);
    if (auto pci_plat = platform_from_pci_device_id(pci_device_id); pci_plat.has_value()) return *pci_plat;
    return default_npu_platform();
}

npu_platform get_device() {
    static const npu_platform platform = detect_device_impl();
    return platform;
}

std::optional<npu_platform> parse_platform(std::string_view text) {
    if (text == platform_id(npu_platform::aie2)) return npu_platform::aie2;
    if (text == platform_id(npu_platform::aie2p)) return npu_platform::aie2p;
    if (text == platform_id(npu_platform::dev04)) return npu_platform::dev04;
    return std::nullopt;
}

}  // namespace utils
