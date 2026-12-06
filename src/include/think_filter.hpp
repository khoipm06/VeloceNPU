/// \file think_filter.hpp
/// \brief Streaming reasoning block formatter for interactive CLI output
#pragma once

#include <ostream>
#include <streambuf>
#include <string>
#include <utility>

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
    std::string pending_;

    static size_t longest_prefix_suffix(const std::string& buf, const std::string& target) {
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
        if (!header_emitted_) {
            if (use_ansi_) {
                out_stream_ << "\033[90m";
            }
            out_stream_ << "<think>\n";
            header_emitted_ = true;
        }
        out_stream_.write(data, static_cast<std::streamsize>(len));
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
        finish();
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
        } else if (!pending_.empty()) {
            out_stream_.write(pending_.data(), static_cast<std::streamsize>(pending_.size()));
            pending_.clear();
        }
        out_stream_.flush();
    }

protected:
    int_type overflow(int_type ch) override {
        if (ch != traits_type::eof()) {
            process_char(traits_type::to_char_type(ch));
        }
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

class cli_think_filter : public std::ostream {
private:
    think_streambuf buf_;

public:
    cli_think_filter(std::ostream& os,
                     std::string start_tag,
                     std::string end_tag,
                     bool start_in_think = false,
                     bool use_ansi = true)
        : std::ostream(&buf_),
          buf_(os, std::move(start_tag), std::move(end_tag), start_in_think, use_ansi) {}

    explicit cli_think_filter(std::ostream& os, bool start_in_think = true, bool use_ansi = true)
        : std::ostream(&buf_), buf_(os, start_in_think, use_ansi) {}

    void finish() {
        buf_.finish();
    }
};
