# Vendored yaml-cpp

This directory is a trimmed, vendored copy of [yaml-cpp](https://github.com/jbeder/yaml-cpp),
replacing the former git submodule.

- Upstream commit: `742e80088f54363dd908fff7bb19649915afe54c` (`yaml-cpp-0.9.0-84-g742e800`, 2026-12-03)
- Every file kept from upstream is unmodified, except:
  - `CMakeLists.txt`: a minimal replacement that builds a static `yaml-cpp::yaml-cpp` target.
  - `src/fptostring.cpp`: `jkj::dragonbox::to_decimal` is replaced by a small `ToDecimal` helper built on
    C++17 `std::to_chars`, so `src/contrib/dragonbox.h` (4200 lines) is not vendored. The rest of the
    formatting logic is unchanged, and output was verified byte-identical to upstream on ~13M values.
    Reapply this change when updating.
- Removed from upstream: tests, docs, tools (`util/`), `src/contrib/` (graph builder, dragonbox),
  install/packaging CMake, Bazel files, and repository metadata.
- Quokka needs both the parser (reading inputs) and the emitter (writing `metadata.yaml`),
  so both are kept.

To update, copy the same set of files from a newer upstream commit, add any new `src/*.cpp`
dependencies they require, and update the hash above.
