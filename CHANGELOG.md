# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-12

### Fixed
- Building from a fresh clone failed: the Cactus C++ engine repository was renamed upstream to `cactus-compute/engine`, and the old URL now hosts a different project, so the pinned submodule commit (v1.5, `776e240`) could not be fetched. The submodule now points to `cactus-compute/engine`; the pinned commit is unchanged.
- README streaming example called methods that do not exist (`with_vad`, `with_realtime_factor`, `feed`, `take_segments`). It now uses the actual API: `insert_samples()`, `process()` and `finalize()`.
- README listed Linux x86_64 as supported; it is not built in CI, because upstream ARM NEON code does not compile on x86_64.
- The 0.2.0 entry below listed `feed()`, `take_segments()` and VAD / realtime-factor builder options that were never part of the API. Corrected.

## [0.2.0] - 2026-01-10

### Added
- Speech-to-Text streaming API support (Cactus v1.5)
- `StreamTranscriber` struct for real-time audio transcription
- `StreamTranscriberBuilder` for configuration (response buffer size)
- `insert_samples()` and `process()` for incremental audio chunk processing, with per-call `StreamTranscribeOptions` (language, timestamps, temperature, initial prompt)
- `finalize()` for flushing remaining audio buffer

### Changed
- Updated Cactus submodule to v1.5
- INT4 quantization support (upstream)
- KV cache quantization support (upstream)
- Improved documentation with streaming transcription examples

### Upstream (Cactus v1.5)
- INT4 quantization for reduced model size
- KV cache quantization for memory efficiency
- Streaming transcription API
- Performance improvements

## [0.1.0] - 2025-12-29

### Added
- Initial release
- Safe Rust bindings for Cactus inference engine
- LLM chat completions with streaming support
- Text, image, and audio embeddings
- Vector search index with semantic similarity
- Whisper-compatible speech-to-text transcription
- Metal GPU acceleration (macOS/iOS)
- Vulkan GPU acceleration (Android) - feature flag
- `Model` struct with `Send + Sync` for thread safety
- `VectorIndex` for document storage and search
- `GenerateOptions` presets (creative, deterministic)
- `TranscribeOptions` with language and timestamp support
- Example programs: simple_chat, embeddings, vector_search, transcribe
- Comprehensive error handling with `thiserror`

[0.2.1]: https://github.com/mrsarac/cactus-rs/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/mrsarac/cactus-rs/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/mrsarac/cactus-rs/releases/tag/v0.1.0
