# Feature Specification: CLI Reasoning Stream Filter

**Spec ID**: `002-cli-reasoning-stream-filter`
**Status**: In Progress

## Problem Statement

Interactive CLI token streaming (`AutoModel::_shared_generate()`) writes each decoded token to its `std::ostream` followed immediately by `std::flush`. The current `think_streambuf` implementation in `src/include/think_filter.hpp` and its caller in `src/runner/runner.cpp` have three functional defects:

1. `think_streambuf::sync()` invokes `flush_buffer()`, which emits `\033[0m` and sets `in_think_mode = false` on the very first token flush. Reasoning formatting therefore breaks after token 1, and closing tags split across token boundaries are flushed early instead of being recognized.
2. `Runner::run()` enables `cli_think_filter(..., true)` whenever `AutoModel::thinking_enabled()` returns `true`. Because the base `AutoModel::thinking_enabled()` defaults to `true`, non-reasoning models are erroneously wrapped as if they started inside a reasoning block.
3. Reasoning tag detection is hardcoded to `"</think>"` with `start_in_think = true`, ignoring the model's detected `chat_format_spec` (such as inline `<think>...</think>` turns, Gemma 4 `<|channel>thought` / `<channel|>` markers, or `chat_format_prefill()` prompt-tail inspection).

## Goals & Acceptance Criteria

1. **Flush-Safe Streaming State Machine**: `think_streambuf::sync()` flushes the underlying stream without terminating reasoning mode or releasing partial tag prefixes held in the match buffer.
2. **Configurable Markers & Inline/Prefilled Detection**: `think_streambuf` / `cli_think_filter` accept configurable opening and closing markers (`start_tag`, `end_tag`), initial state (`start_in_think`), and optional ANSI styling (`use_ansi`), supporting both prefilled turns (where the prompt opened the reasoning block) and inline blocks (where the model emits both start and end markers).
3. **Clean Terminal & Stream Finalization**: `cli_think_filter::finish()` (and `~think_streambuf()`) flushes any residual partial tag bytes without data loss and emits `\033[0m` if the stream terminates while still inside a styled reasoning block.
4. **Whitespace & Empty Block Hygiene**: Empty reasoning blocks (such as `<think></think>` or `<think>\n</think>`) are suppressed cleanly, and redundant blank lines at block boundaries are collapsed.
5. **Chat-Format-Driven Runner Integration**: `Runner::run()` selects `cli_harmony_filter` for Harmony (`gpt-oss`) formats, `cli_think_filter` only when `chat_format_spec::has_reasoning()` is true with `start_in_think` derived from `chat_format_prefill(spec, meta_info.prompt_tail, meta_info.continue_final_message)`, and plain `base_ostream` otherwise. Output flows through `wstream_buf` so multi-byte UTF-8 sequences stay intact across token boundaries while flushing promptly.
6. **Automated Unit Test Coverage**: A standalone C++ test suite in `src/test/think_filter/` verifies single-token flushes, split tags, false tag prefixes, overlapping tag prefixes, empty blocks, truncated unclosed blocks, multiple blocks, Gemma 4 markers, plain-text mode, and `chat_format_prefill` integration, and runs in `.github/workflows/cpu-tests.yml`.
