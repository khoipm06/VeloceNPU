# Tasks: CLI Reasoning Stream Filter

**Spec ID**: `002-cli-reasoning-stream-filter`

Each task corresponds to one atomic git commit.

- [x] **T005**: Author Spec 002 specification, plan, and task breakdown (`specs/002-cli-reasoning-stream-filter/`).
  - Verify: `python3 .github/script/ci/check_internal_refs.py` passes.
- [ ] **T006**: Redesign `src/include/think_filter.hpp` as a flush-safe streaming reasoning state machine and add `sync()` forwarding to `src/include/wstream_buf.hpp`.
  - Verify: `ninja -C src/build-xrt flm` builds cleanly.
- [ ] **T007**: Wire `cli_think_filter` in `src/runner/runner.cpp` using `AutoModel::get_chat_format()` and `chat_format_prefill()`.
  - Verify: `ninja -C src/build-xrt flm` builds cleanly and `flm validate` runs cleanly.
- [ ] **T008**: Add standalone unit test suite `src/test/think_filter/` and wire into `.github/workflows/cpu-tests.yml`.
  - Verify: `cmake -S src/test/think_filter -B /tmp/flm-test-think && cmake --build /tmp/flm-test-think -j && ctest --test-dir /tmp/flm-test-think --output-on-failure` passes 100%, and CI YAML validates.
