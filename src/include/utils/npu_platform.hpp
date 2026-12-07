/// \file npu_platform.hpp
/// \brief the NPU generation a build runs on (aie2p vs dev04)
/// \note  The generation is a property of the silicon, not of the build: it
///        says which model artifacts this machine can run at all, and the
///        catalog in model_list.json names one on every entry. Which *kernels*
///        execute them is a second, independent axis with its own vocabulary --
///        see kFlmBackendId and kCoreBackendId in AutoModel/model_backend.hpp --
///        and neither one implies the other.
/// \note  dev04 names silicon that has not been announced. When it ships,
///        this enumerator, the string platform_id() returns, and the catalog
///        key in model_list.json are the whole of the rename; nothing on disk
///        and nothing a user has downloaded is named after it.
#pragma once

#include <atomic>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

namespace utils {

/// \brief NPU generation an FLM build targets
enum class npu_platform {
    aie2,     ///< the AIE2 generation: Phoenix / Hawk Point (XDNA 1, 4/5 cols)
    aie2p,    ///< the AIE2P generation: Strix / Strix Halo / Krackan Point (XDNA 2, 8 cols)
    dev04     ///< the next NPU generation, not yet announced
};

/// \brief the catalog id for a platform, as written in model_list.json
/// \param platform the platform
/// \return "aie2", "aie2p", or "dev04"
constexpr std::string_view platform_id(npu_platform platform) {
    switch (platform) {
        case npu_platform::aie2: return "aie2";
        case npu_platform::dev04: return "dev04";
        case npu_platform::aie2p:
        default:
            return "aie2p";
    }
}

/// \brief the generation assumed when nothing identifies one
constexpr npu_platform default_npu_platform() { return npu_platform::aie2p; }

/// \brief the generation corelib's name for this machine's NPU stands for
/// \param arch what corelib reports: "npu_aiem", "npu_aie2p", "npu_aie2", or "" for none it knows
constexpr npu_platform platform_from_corelib_arch(std::string_view arch) {
    if (arch == "npu_aiem") return npu_platform::dev04;
    if (arch == "npu_aie2") return npu_platform::aie2;
    return default_npu_platform();
}

/// \brief map a Linux PCI device ID from /sys/class/accel/accel*/device/device to an NPU generation
/// \param pci_id hex device id string, e.g. "0x1502" (AIE2) or "0x17f0" (AIE2P)
/// \return the generation, or nullopt when unrecognized
constexpr std::optional<npu_platform> platform_from_pci_device_id(std::string_view pci_id) {
    if (pci_id == "0x1502" || pci_id == "0X1502") return npu_platform::aie2;
    if (pci_id == "0x17f0" || pci_id == "0x17F0" || pci_id == "0X17f0" || pci_id == "0X17F0") {
        return npu_platform::aie2p;
    }
    return std::nullopt;
}

/// \brief ask the machine which NPU generation it has
/// \return the generation of the NPU in this host
/// \note Precedence: VELOCE_PLATFORM > FLM_FORCE_PLATFORM > corelib arch > Linux accel PCI ID > default_npu_platform().
///       Evaluated once per process.
npu_platform get_device();

/// \brief parse a catalog platform id
/// \param text the id, e.g. "aie2", "aie2p", or "dev04"
/// \return the platform, or nullopt when the id is unknown
inline std::optional<npu_platform> parse_platform(std::string_view text) {
    if (text == platform_id(npu_platform::aie2)) return npu_platform::aie2;
    if (text == platform_id(npu_platform::aie2p)) return npu_platform::aie2p;
    if (text == platform_id(npu_platform::dev04)) return npu_platform::dev04;
    return std::nullopt;
}

/// \brief pure platform resolution used by get_device() and unit tests
inline npu_platform resolve_platform(std::string_view env_veloce,
                                     std::string_view env_force,
                                     std::string_view corelib_arch,
                                     std::string_view pci_device_id) {
    if (auto parsed = parse_platform(env_veloce); parsed.has_value()) return *parsed;
    if (auto parsed = parse_platform(env_force); parsed.has_value()) return *parsed;
    if (!corelib_arch.empty()) return platform_from_corelib_arch(corelib_arch);
    if (auto pci_plat = platform_from_pci_device_id(pci_device_id); pci_plat.has_value()) return *pci_plat;
    return default_npu_platform();
}

/// \brief probe Linux accel sysfs for a recognized AMD NPU PCI device id
inline std::string probe_linux_pci_device_id() {
#if defined(__linux__)
    for (int i = 0; i < 16; ++i) {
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

namespace detail {
inline std::atomic<int>& cached_device_platform() {
    static std::atomic<int> cached{-1};
    return cached;
}
}  // namespace detail

/// \brief header-only check for AIE2 (NPU1) hosts, usable without linking npu_platform.cpp.
/// Reuses the platform already resolved by get_device() when available (including corelib detection).
inline bool is_aie2_host() {
    const int cached = detail::cached_device_platform().load(std::memory_order_acquire);
    if (cached >= 0) {
        return static_cast<npu_platform>(cached) == npu_platform::aie2;
    }
    const char* env_veloce = std::getenv("VELOCE_PLATFORM");
    const char* env_force = std::getenv("FLM_FORCE_PLATFORM");
    const std::string pci_id = probe_linux_pci_device_id();
    return resolve_platform(
               env_veloce ? std::string_view(env_veloce) : std::string_view{},
               env_force ? std::string_view(env_force) : std::string_view{},
               std::string_view{},
               pci_id) == npu_platform::aie2;
}

}  // namespace utils
