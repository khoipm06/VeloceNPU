# Implementation Plan: CLI Reasoning Stream Filter

**Spec ID**: `002-cli-reasoning-stream-filter`

## Architecture & Design

### 1. Streaming State Machine (`src/include/think_filter.hpp`)
- Replace the single-flag buffer with an explicit state machine parameterized by:
  - `start_tag` (default `"<think>"`)
  - `end_tag` (default `"</think>"`)
  - `start_in_think` (default `false`)
  - `use_ansi` (default `true`)
- Track `in_think_`, `header_emitted_`, `last_body_char_`, `trim_leading_newlines_`, `finished_`, and `pending_` (minimal partial-prefix buffer bounded by `max(start_tag.size(), end_tag.size()) - 1`).
- Implement `xsputn()` and `overflow()` feeding `process_char(char)` so both bulk writes and single-character writes work without overhead.
- Implement `sync()` to flush `out_stream` only; never modify state or flush `pending_`.
- Implement `finish()` (idempotent, invoked on explicit completion and in `~think_streambuf()`):
  - Flush any non-empty `pending_` bytes (emitting the opening header first if currently inside a reasoning block).
  - If `in_think_ && header_emitted_ && use_ansi_`, write `"\033[0m"` to restore terminal attributes.
  - Flush `out_stream`.

### 2. UTF-8 Stream Flushing (`src/include/wstream_buf.hpp`)
- Override `sync()` in `wstream_buf` to forward `os.flush()`, enabling `cli_think_filter` to wrap `base_ostream` without delaying token display while preserving multi-byte UTF-8 boundary reassembly.

### 3. Runner Integration (`src/runner/runner.cpp`)
- Inspect `const chat_format_spec& fmt = auto_chat_engine->get_chat_format()`.
- Use `cli_harmony_filter` when `fmt.kind == chat_format_kind::HARMONY` or model name contains `"gpt-oss"`.
- Else when `fmt.has_reasoning()`:
  - Compute `prefill = chat_format_prefill(fmt, meta_info.prompt_tail, meta_info.continue_final_message)`.
  - Derive `start_in_think = !prefill.empty() && prefill == fmt.reasoning_start`.
  - Construct `cli_think_filter think_filter_ostream(base_ostream, fmt.reasoning_start, fmt.reasoning_end, start_in_think, true)`.
  - Invoke `think_filter_ostream.finish()` after generation finishes (and automatically via destructor on exception).
- Else stream directly to `base_ostream`.

### 4. Standalone Unit Tests (`src/test/think_filter/`)
- Minimal CMake project building `test_think_filter` against `src/include` and `src/common/chat/chat_format.cpp`.
- Wire `think-filter` job into `.github/workflows/cpu-tests.yml`.
