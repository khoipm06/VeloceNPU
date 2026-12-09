/// \file test_think_filter.cpp
/// \brief Unit tests for cli_think_filter / think_streambuf and chat_format_prefill integration

#include "think_filter.hpp"
#include "wstream_buf.hpp"
#include "chat/chat_format.hpp"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check_eq(const std::string& actual, const std::string& expected, const char* label) {
    if (actual != expected) {
        std::cerr << "FAIL [" << label << "]\n"
                  << "  expected (" << expected.size() << "): [" << expected << "]\n"
                  << "  actual   (" << actual.size() << "): [" << actual << "]\n";
        ++g_failures;
    }
}

void check_true(bool cond, const char* label) {
    if (!cond) {
        std::cerr << "FAIL [" << label << "]\n";
        ++g_failures;
    }
}

std::string stream_chunks(const std::vector<std::string>& chunks,
                          const std::string& start_tag,
                          const std::string& end_tag,
                          bool start_in_think,
                          bool use_ansi,
                          bool flush_every_chunk = true,
                          bool call_explicit_finish = true) {
    std::ostringstream out;
    {
        cli_think_filter filter(out, start_tag, end_tag, start_in_think, use_ansi);
        for (const auto& chunk : chunks) {
            filter << chunk;
            if (flush_every_chunk) {
                filter << std::flush;
            }
        }
        if (call_explicit_finish) {
            filter.finish();
        }
    }
    return out.str();
}

void test_prefilled_token_flushes_and_split_close() {
    // Regression test: AutoModel::_shared_generate flushes after every token.
    const std::vector<std::string> tokens = {
        "\n", "Step", " 1:", " 2+2", "=4", ".", "<", "/", "thi", "nk>", "\n\n", "The ", "answer ", "is 4."
    };
    const std::string got = stream_chunks(tokens, "<think>", "</think>", true, true);
    const std::string expected =
        "\033[90m<think>\nStep 1: 2+2=4.\n</think>\033[0m\n\nThe answer is 4.";
    check_eq(got, expected, "prefilled_token_flushes_and_split_close");
}

void test_byte_by_byte_inline_think() {
    const std::string input = "Intro <think>\nReason A\n</think>\n\nFinal answer.";
    std::vector<std::string> bytes;
    for (char c : input) {
        bytes.emplace_back(1, c);
    }
    const std::string got = stream_chunks(bytes, "<think>", "</think>", false, true);
    const std::string expected =
        "Intro \033[90m<think>\nReason A\n</think>\033[0m\n\nFinal answer.";
    check_eq(got, expected, "byte_by_byte_inline_think");
}

void test_false_tag_prefixes_and_overlaps() {
    const std::string got_close = stream_chunks(
        {"a", "</thi", "X", " ", "</thi", "</think>", "ok"},
        "<think>", "</think>", true, false);
    check_eq(got_close, "<think>\na</thiX </thi\n</think>\n\nok", "false_close_prefix_and_overlap");

    const std::string got_open = stream_chunks(
        {"<thi", "Y", " ", "<", "<think>", "body", "</think>", "done"},
        "<think>", "</think>", false, false);
    check_eq(got_open, "<thiY <<think>\nbody\n</think>\n\ndone", "false_open_prefix_and_overlap");
}

void test_empty_think_blocks_suppressed() {
    check_eq(stream_chunks({"</think>", "\n", "Answer"}, "<think>", "</think>", true, true),
             "Answer", "prefilled_immediate_close");

    check_eq(stream_chunks({"\n", "</think>", "\n\n", "Answer"}, "<think>", "</think>", true, true),
             "Answer", "prefilled_newline_only_close");

    check_eq(stream_chunks({"<think>", "</think>", "Answer"}, "<think>", "</think>", false, true),
             "Answer", "inline_empty_think");

    check_eq(stream_chunks({"<think>", "\n", "</think>", "\n", "Answer"}, "<think>", "</think>", false, true),
             "Answer", "inline_newline_empty_think");

    check_eq(stream_chunks({}, "<think>", "</think>", true, true),
             "", "prefilled_zero_tokens");

    check_eq(stream_chunks({"   ", "\t\n  ", "</think>", "\n", "Answer"}, "<think>", "</think>", true, true),
             "Answer", "prefilled_whitespace_only_suppressed");

    check_eq(stream_chunks({"<think>", "  \t\n ", "</think>", "\n", "Answer"}, "<think>", "</think>", false, true),
             "Answer", "inline_whitespace_only_suppressed");

    check_eq(stream_chunks({"   ", "\t"}, "<think>", "</think>", true, true),
             "", "prefilled_whitespace_only_truncated_no_ansi");

    check_eq(stream_chunks({"\n", "  indented line", "</think>", "\n", "Done"}, "<think>", "</think>", true, false),
             "<think>\n  indented line\n</think>\n\nDone", "preserves_leading_indentation_when_non_empty");

    // Regression: spaces on a preceding blank line must not bleed into the next line's indentation.
    check_eq(stream_chunks({"  ", "\n", "  thought", "</think>", "\n", "Done"}, "<think>", "</think>", true, false),
             "<think>\n  thought\n</think>\n\nDone", "multiline_leading_ws_resets_at_newline");

    check_eq(stream_chunks({"  \n  thought", "</think>", "\n", "Done"}, "<think>", "</think>", true, false),
             "<think>\n  thought\n</think>\n\nDone", "multiline_leading_ws_single_chunk_resets");

    check_eq(stream_chunks({"\t", "\r", "\n", "  thought", "</think>", "\n", "Done"}, "<think>", "</think>", true, false),
             "<think>\n  thought\n</think>\n\nDone", "multiline_leading_ws_resets_at_crlf");

    check_eq(stream_chunks({"  ", "\n", "  ", "\n", "</think>", "\n", "Answer"}, "<think>", "</think>", true, true),
             "Answer", "multiline_whitespace_only_suppressed");
}

void test_ansi_color_policy() {
    check_true(should_use_ansi_color(true, nullptr, "xterm-256color"), "tty_default_ansi_on");
    check_true(should_use_ansi_color(true, "", "xterm-256color"), "tty_empty_no_color_ansi_on");
    check_true(!should_use_ansi_color(false, nullptr, "xterm-256color"), "non_tty_ansi_off");
    check_true(!should_use_ansi_color(true, "1", "xterm-256color"), "no_color_disables_ansi");
    check_true(!should_use_ansi_color(true, nullptr, "dumb"), "term_dumb_disables_ansi");
}

void test_truncated_unclosed_and_partial_tail() {
    // Truncated mid-reasoning with partial end tag: must flush partial bytes and reset ANSI.
    const std::string got_trunc = stream_chunks(
        {"Thinking hard", "</thi"}, "<think>", "</think>", true, true, true, false /*destructor finish*/);
    check_eq(got_trunc, "\033[90m<think>\nThinking hard</thi\033[0m", "truncated_reasoning_destructor");

    // Partial start tag at end of normal output: must flush losslessly without ANSI.
    const std::string got_tail = stream_chunks(
        {"Hello ", "<thi"}, "<think>", "</think>", false, true);
    check_eq(got_tail, "Hello <thi", "partial_start_tag_at_eof");
}

void test_multiple_blocks_and_plain_mode() {
    const std::string got = stream_chunks(
        {"<think>", "first", "</think>", "\nmid ", "<think>", "second\n", "</think>", "\nend"},
        "<think>", "</think>", false, false);
    check_eq(got,
             "<think>\nfirst\n</think>\n\nmid <think>\nsecond\n</think>\n\nend",
             "multiple_blocks_plain");
}

void test_gemma4_custom_markers() {
    const std::vector<std::string> chunks = {
        "\n", "Check math", "<chan", "nel|>", "\n", "42"
    };
    const std::string got_prefilled = stream_chunks(
        chunks, "<|channel>thought", "<channel|>", true, true);
    check_eq(got_prefilled,
             "\033[90m<think>\nCheck math\n</think>\033[0m\n\n42",
             "gemma4_prefilled");

    const std::vector<std::string> inline_chunks = {
        "<|chan", "nel>thought", "\n", "Check math", "<chan", "nel|>", "\n", "42"
    };
    const std::string got_inline = stream_chunks(
        inline_chunks, "<|channel>thought", "<channel|>", false, false);
    check_eq(got_inline,
             "<think>\nCheck math\n</think>\n\n42",
             "gemma4_inline");
}

void test_utf8_through_wstream_buf_and_think_filter() {
    std::ostringstream sink;
    wstream_buf utf8_buf(sink);
    std::ostream base_os(&utf8_buf);

    // Multi-byte UTF-8 ("Tiếng Việt 🚀") split one byte at a time with flush after each byte.
    const std::string payload = "Suy nghĩ: Tiếng Việt 🚀</think>\nTrả lời: 42 🚀";
    {
        cli_think_filter filter(base_os, "<think>", "</think>", true, true);
        for (char c : payload) {
            filter.put(c);
            filter.flush();
        }
        filter.finish();
    }
    const std::string expected =
        "\033[90m<think>\nSuy nghĩ: Tiếng Việt 🚀\n</think>\033[0m\n\nTrả lời: 42 🚀";
    check_eq(sink.str(), expected, "utf8_split_through_wstream_buf");
}

void test_chat_format_prefill_integration() {
    const chat_format_spec lfm3_fmt = chat_format_make(chat_format_kind::QWEN_XML, true);
    check_true(lfm3_fmt.has_reasoning(), "lfm3_has_reasoning");

    // Thinking enabled: template ends with <think>
    const std::string prefill_on = chat_format_prefill(lfm3_fmt, "<|im_start|>assistant\n<think>\n");
    check_eq(prefill_on, "<think>", "lfm3_prefill_thinking_on");

    // Thinking disabled: template closes empty <think></think>
    const std::string prefill_off = chat_format_prefill(lfm3_fmt, "<|im_start|>assistant\n<think></think>\n");
    check_eq(prefill_off, "", "lfm3_prefill_thinking_off");

    // Plain non-reasoning model: must not activate think_filter
    const chat_format_spec plain_fmt = chat_format_make(chat_format_kind::CONTENT_ONLY, false);
    check_true(!plain_fmt.has_reasoning(), "plain_no_reasoning");

    // Gemma 4 reasoning format
    const chat_format_spec gemma4_fmt = chat_format_make(chat_format_kind::GEMMA4, true);
    check_true(gemma4_fmt.has_reasoning(), "gemma4_has_reasoning");
    check_eq(chat_format_prefill(gemma4_fmt, "<|turn>model\n<|channel>thought\n"),
             "<|channel>thought", "gemma4_prefill_on");
    check_eq(chat_format_prefill(gemma4_fmt, "<|turn>model\n<|channel>thought\n<channel|>"),
             "", "gemma4_prefill_off");

    // Constructor overload taking chat_format_spec + RAII destructor finish on exception
    {
        std::ostringstream out;
        try {
            cli_think_filter filter(out, lfm3_fmt, "<|im_start|>assistant\n<think>\n", false, true);
            filter << "Step 1" << std::flush;
            throw std::runtime_error("simulated abort");
        } catch (const std::runtime_error&) {
        }
        check_eq(out.str(), "\033[90m<think>\nStep 1\033[0m", "chat_format_ctor_raii_finish_on_throw");
    }
    {
        std::ostringstream out;
        {
            cli_think_filter filter(out, lfm3_fmt, "<|im_start|>assistant\n<think></think>\n", false, false);
            filter << "Direct answer";
        }
        check_eq(out.str(), "Direct answer", "chat_format_ctor_thinking_off");
    }
}

void test_scoped_sigint_cancel() {
    {
        ScopedSigintCancel guard;
        check_true(!guard.cancelled(), "sigint_initially_false");
        auto cb = guard.callback();
        check_true(!cb(), "sigint_cb_initially_false");
        std::raise(SIGINT);
        check_true(guard.cancelled(), "sigint_sets_cancelled");
        check_true(cb(), "sigint_cb_reflects_cancelled");
    }
    // Consecutive turn after a cancelled turn must start clean and cancel again on a second SIGINT.
    {
        ScopedSigintCancel guard2;
        check_true(!guard2.cancelled(), "sigint_second_turn_starts_clean");
        std::raise(SIGINT);
        check_true(guard2.cancelled(), "sigint_second_turn_cancels");
    }
}

void test_streambuf_edge_cases() {
    // overflow(eof) must return not_eof(eof) per std::streambuf contract.
    struct ExposedThinkBuf : public think_streambuf {
        using think_streambuf::think_streambuf;
        using think_streambuf::overflow;
    };
    {
        std::ostringstream out;
        ExposedThinkBuf buf(out, false, false);
        check_true(buf.overflow(std::char_traits<char>::eof()) != std::char_traits<char>::eof(),
                   "overflow_eof_returns_not_eof");
    }

    // Destructor must swallow stream exceptions rather than calling std::terminate.
    struct ThrowingBuf : public std::streambuf {
        int sync() override { throw std::runtime_error("simulated flush failure"); }
        int_type overflow(int_type) override { throw std::runtime_error("simulated write failure"); }
    };
    {
        ThrowingBuf tbuf;
        std::ostream tos(&tbuf);
        tos.exceptions(std::ios::badbit | std::ios::failbit);
        {
            cli_think_filter filter(tos, "<think>", "</think>", true, true);
            (void)filter;
        }
        check_true(true, "think_streambuf_dtor_noexcept_on_throwing_stream");
    }
}

} // namespace

int main() {
    test_prefilled_token_flushes_and_split_close();
    test_byte_by_byte_inline_think();
    test_false_tag_prefixes_and_overlaps();
    test_empty_think_blocks_suppressed();
    test_truncated_unclosed_and_partial_tail();
    test_multiple_blocks_and_plain_mode();
    test_gemma4_custom_markers();
    test_utf8_through_wstream_buf_and_think_filter();
    test_ansi_color_policy();
    test_chat_format_prefill_integration();
    test_scoped_sigint_cancel();
    test_streambuf_edge_cases();

    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "test_think_filter: all checks passed\n";
    return EXIT_SUCCESS;
}
