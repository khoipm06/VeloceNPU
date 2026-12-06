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
    if (pci_id == "0x1502") return npu_platform::aie2;
    if (pci_id == "0x17f0") return npu_platform::aie2p;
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
std::optional<npu_platform> parse_platform(std::string_view text);

/// \brief pure platform resolution used by get_device() and unit tests
npu_platform resolve_platform(std::string_view env_veloce,
                              std::string_view env_force,
                              std::string_view corelib_arch,
                              std::string_view pci_device_id);

}  // namespace utils
