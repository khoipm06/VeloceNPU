/// \file lfm3_q4nx_convert.cpp
/// \brief Standalone CLI tool to convert LiquidAI LFM3 text/VL/Audio/Omni safetensors
///        checkpoints into canonical VeloceNPU Q4NX files.

#include "models/lfm3/lfm3_q4nx_convert.hpp"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>

static void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " <input.safetensors|model_dir> [output.q4nx] [--mm-bf16]\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string input_arg;
    std::string output_arg;
    flm::lfm3::ConvertOptions opts;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--mm-bf16") {
            opts.multimodal_bf16 = true;
        } else if (input_arg.empty()) {
            input_arg = arg;
        } else if (output_arg.empty()) {
            output_arg = arg;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (input_arg.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    namespace fs = std::filesystem;
    fs::path in_path(input_arg);
    std::error_code ec;
    if (fs::is_directory(in_path, ec) && !ec) {
        if (output_arg.empty()) {
            output_arg = (in_path / "model.q4nx").string();
        }
        in_path /= "model.safetensors";
    } else if (output_arg.empty()) {
        output_arg = (in_path.parent_path() / "model.q4nx").string();
    }

    opts.progress = [](size_t done, size_t total, const std::string& name) {
        if (done == 1 || done == total || (done % 50) == 0) {
            std::cerr << "[lfm3_q4nx_convert] " << done << "/" << total << " (" << name << ")\n";
        }
    };

    try {
        const auto t0 = std::chrono::steady_clock::now();
        const auto st = flm::lfm3::convert_safetensors_to_q4nx(in_path.string(), output_arg, opts);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "Converted " << in_path.string() << " -> " << output_arg << " in " << sec << " s\n"
                  << "  tensors: " << st.tensors_written
                  << " (Q4_0=" << st.q4_0_tensors
                  << ", Q4_1=" << st.q4_1_tensors
                  << ", BF16=" << st.bf16_tensors
                  << ", skipped=" << st.skipped_tensors << ")\n"
                  << "  modalities: vision=" << (st.has_vision ? "yes" : "no")
                  << ", audio=" << (st.has_audio ? "yes" : "no") << "\n"
                  << "  output size: " << (static_cast<double>(st.output_bytes) / (1024.0 * 1024.0)) << " MiB\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
