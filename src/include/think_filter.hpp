/// \file think_filter.hpp
/// \brief Streaming reasoning block formatter for interactive CLI output
#pragma once

#include "chat/chat_format.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <ostream>
#include <streambuf>
#include <string>
#include <string_view>
#include <utility>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

/// \brief Decide whether CLI output should include ANSI color escape sequences.
/// Respects TTY detection, the NO_COLOR standard (non-empty disables color), and TERM=dumb.
inline bool should_use_ansi_color(bool is_tty, const char* no_color_env, const char* term_env) {
    if (!is_tty) {
        return false;
    }
    if (no_color_env != nullptr && no_color_env[0] != '\0') {
        return false;
    }
    if (term_env != nullptr && std::string_view(term_env) == "dumb") {
        return false;
    }
    return true;
}

/// \brief Query whether stdout is an interactive terminal that allows ANSI escape codes.
inline bool cli_stdout_supports_ansi() {
#if defined(_WIN32)
    const bool is_tty = (_isatty(_fileno(stdout)) != 0);
#else
    const bool is_tty = (isatty(STDOUT_FILENO) != 0);
#endif
    return should_use_ansi_color(is_tty, std::getenv("NO_COLOR"), std::getenv("TERM"));
}

namespace flm::cli {

inline volatile std::sig_atomic_t g_sigint_cancelled = 0;

inline void sigint_cancel_handler(int) {
    g_sigint_cancelled = 1;
}

/// \brief Scoped SIGINT handler that converts Ctrl-C into an in-turn cancellation flag.
class ScopedSigintCancel {
public:
    ScopedSigintCancel() : prev_(install_handler()) {}
    ~ScopedSigintCancel() {
        if (prev_ != SIG_ERR) {
            std::signal(SIGINT, prev_);
        }
        g_sigint_cancelled = 0;
    }
    ScopedSigintCancel(const ScopedSigintCancel&) = delete;
    ScopedSigintCancel& operator=(const ScopedSigintCancel&) = delete;

    bool cancelled() const {
        return g_sigint_cancelled != 0;
    }

    std::function<bool()> callback() const {
        return [this]() { return this->cancelled(); };
    }

private:
    static void (*install_handler())(int) {
        g_sigint_cancelled = 0;
        return std::signal(SIGINT, sigint_cancel_handler);
    }

    void (*prev_)(int);
};

}  // namespace flm::cli

using flm::cli::ScopedSigintCancel;

class think_streambuf : public std::streambuf {
private:
    std::ostream& out_stream_;
    std::string start_tag_;
    std::string end_tag_;
    bool in_think_;
    bool use_ansi_;
    bool header_emitted_ = false;
    bool trim_post_close_newlines_ = false;
    bool finished_ = false;
    char last_body_char_ = '\0';
    std::string leading_ws_;
    std::string pending_;

    static size_t longest_prefix_suffix(const std::string& buf, const std::string& target) {
        if (buf.size() <= 1 || target.empty()) {
            return 0;
        }
        const size_t max_len = buf.size() - 1;
        for (size_t len = max_len; len > 0; --len) {
            if (len <= target.size() &&
                target.compare(0, len, buf, buf.size() - len, len) == 0) {
                return len;
            }
        }
        return 0;
    }

    void emit_think_body(const char* data, size_t len) {
        if (len == 0) {
            return;
        }
        size_t pos = 0;
        if (!header_emitted_) {
            while (pos < len) {
                const char ch = data[pos];
                if (ch == '\r' || ch == '\n') {
                    leading_ws_.clear();
                    ++pos;
                } else if (ch == ' ' || ch == '\t') {
                    leading_ws_.push_back(ch);
                    ++pos;
                } else {
                    break;
                }
            }
            if (pos == len) {
                return;
            }
            if (use_ansi_) {
                out_stream_ << "\033[90m";
            }
            out_stream_ << "<think>\n";
            header_emitted_ = true;
            if (!leading_ws_.empty()) {
                out_stream_.write(leading_ws_.data(), static_cast<std::streamsize>(leading_ws_.size()));
                leading_ws_.clear();
            }
        }
        const size_t rem = len - pos;
        out_stream_.write(data + pos, static_cast<std::streamsize>(rem));
        last_body_char_ = data[len - 1];
    }

    void process_char(char c) {
        if (end_tag_.empty()) {
            out_stream_.put(c);
            return;
        }

        if (in_think_) {
            if (!header_emitted_ && pending_.empty() &&
                (c == '\r' || c == '\n') && c != end_tag_[0]) {
                leading_ws_.clear();
                return;
            }

            pending_.push_back(c);
            if (pending_.size() <= end_tag_.size() &&
                end_tag_.compare(0, pending_.size(), pending_) == 0) {
                if (pending_.size() == end_tag_.size()) {
                    pending_.clear();
                    if (header_emitted_) {
                        if (last_body_char_ != '\n') {
                            out_stream_.put('\n');
                        }
                        out_stream_ << "</think>";
                        if (use_ansi_) {
                            out_stream_ << "\033[0m";
                        }
                        out_stream_ << "\n\n";
                    }
                    in_think_ = false;
                    header_emitted_ = false;
                    last_body_char_ = '\0';
                    leading_ws_.clear();
                    trim_post_close_newlines_ = true;
                }
                return;
            }

            const size_t matched_len = longest_prefix_suffix(pending_, end_tag_);
            const size_t emit_len = pending_.size() - matched_len;
            emit_think_body(pending_.data(), emit_len);
            pending_.erase(0, emit_len);
            return;
        }

        if (trim_post_close_newlines_) {
            if (c == '\r' || c == '\n') {
                return;
            }
            trim_post_close_newlines_ = false;
        }

        if (start_tag_.empty()) {
            out_stream_.put(c);
            return;
        }

        pending_.push_back(c);
        if (pending_.size() <= start_tag_.size() &&
            start_tag_.compare(0, pending_.size(), pending_) == 0) {
            if (pending_.size() == start_tag_.size()) {
                pending_.clear();
                in_think_ = true;
                header_emitted_ = false;
                last_body_char_ = '\0';
                leading_ws_.clear();
            }
            return;
        }

        const size_t matched_len = longest_prefix_suffix(pending_, start_tag_);
        const size_t emit_len = pending_.size() - matched_len;
        out_stream_.write(pending_.data(), static_cast<std::streamsize>(emit_len));
        pending_.erase(0, emit_len);
    }

public:
    think_streambuf(std::ostream& os,
                    std::string start_tag,
                    std::string end_tag,
                    bool start_in_think = false,
                    bool use_ansi = true)
        : out_stream_(os),
          start_tag_(std::move(start_tag)),
          end_tag_(std::move(end_tag)),
          in_think_(start_in_think && !end_tag_.empty()),
          use_ansi_(use_ansi) {}

    explicit think_streambuf(std::ostream& os, bool start_in_think = true, bool use_ansi = true)
        : think_streambuf(os, "<think>", "</think>", start_in_think, use_ansi) {}

    ~think_streambuf() override {
        try {
            finish();
        } catch (...) {
        }
    }

    void finish() {
        if (finished_) {
            return;
        }
        finished_ = true;
        if (in_think_) {
            if (!pending_.empty()) {
                emit_think_body(pending_.data(), pending_.size());
                pending_.clear();
            }
            if (header_emitted_ && use_ansi_) {
                out_stream_ << "\033[0m";
            }
            in_think_ = false;
            header_emitted_ = false;
            leading_ws_.clear();
        } else if (!pending_.empty()) {
            out_stream_.write(pending_.data(), static_cast<std::streamsize>(pending_.size()));
            pending_.clear();
        }
        out_stream_.flush();
    }

protected:
    int_type overflow(int_type ch) override {
        if (ch == traits_type::eof()) {
            return traits_type::not_eof(ch);
        }
        process_char(traits_type::to_char_type(ch));
        return ch;
    }

    std::streamsize xsputn(const char* s, std::streamsize n) override {
        for (std::streamsize i = 0; i < n; ++i) {
            process_char(s[i]);
        }
        return n;
    }

    int sync() override {
        out_stream_.flush();
        return 0;
    }
};

namespace flm::cli::detail {

struct think_streambuf_holder {
    think_streambuf buf_;

    think_streambuf_holder(std::ostream& os,
                           std::string start_tag,
                           std::string end_tag,
                           bool start_in_think,
                           bool use_ansi)
        : buf_(os, std::move(start_tag), std::move(end_tag), start_in_think, use_ansi) {}

    think_streambuf_holder(std::ostream& os, bool start_in_think, bool use_ansi)
        : buf_(os, start_in_think, use_ansi) {}
};

}  // namespace flm::cli::detail

class cli_think_filter : private flm::cli::detail::think_streambuf_holder, public std::ostream {
public:
    cli_think_filter(std::ostream& os,
                     std::string start_tag,
                     std::string end_tag,
                     bool start_in_think = false,
                     bool use_ansi = true)
        : flm::cli::detail::think_streambuf_holder(
              os, std::move(start_tag), std::move(end_tag), start_in_think, use_ansi),
          std::ostream(&buf_) {}

    explicit cli_think_filter(std::ostream& os, bool start_in_think = true, bool use_ansi = true)
        : flm::cli::detail::think_streambuf_holder(os, start_in_think, use_ansi),
          std::ostream(&buf_) {}

    cli_think_filter(std::ostream& os,
                     const chat_format_spec& chat_fmt,
                     const std::string& prompt_tail,
                     bool continue_final_message,
                     bool use_ansi = cli_stdout_supports_ansi())
        : flm::cli::detail::think_streambuf_holder(
              os,
              chat_fmt.reasoning_start,
              chat_fmt.reasoning_end,
              starts_in_think(chat_fmt, prompt_tail, continue_final_message),
              use_ansi),
          std::ostream(&buf_) {}

    static bool starts_in_think(const chat_format_spec& chat_fmt,
                                const std::string& prompt_tail,
                                bool continue_final_message) {
        const std::string prefill = chat_format_prefill(
            chat_fmt, prompt_tail, continue_final_message);
        return !prefill.empty() && prefill == chat_fmt.reasoning_start;
    }

    void finish() {
        buf_.finish();
    }
};
