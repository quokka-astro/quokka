#!/bin/bash
# Runs inside a symphony-lite container, started by spur-ci. CI_SRC is a
# writable copy of the checkout, CI_BUILD the build directory, and /artifacts
# is kept after the job. CI_STAGE says what to do:
#   build  configure and build (no GPU; a cpu-partition job on the GPU's host)
#   test   run the test suite in the build tree the build stage left
#   all    both, in one job (the cpu backend)
# Quokka is built in 3D, as in the other GPU CI. With CI_CACHE (a directory
# that persists across runs on the host), compilation goes through ccache.
#
#   build_and_test.sh <cpu|cuda|rocm> full
#   build_and_test.sh <cpu|cuda|rocm> quick <problem>...
#
# full builds everything and runs the whole suite with canary. quick, like
# Azure's quick pipelines, builds only the given problems (directories under
# src/problems/) and runs their tests with ctest; a problem that defines no
# target in 3D is skipped. Both leave out the tests in SKIP.
set -euo pipefail
BACKEND=${1:?usage: build_and_test.sh <cpu|cuda|rocm> full|quick <problem>...}
SUITE=${2:?usage: build_and_test.sh <cpu|cuda|rocm> full|quick <problem>...}
shift 2
case $SUITE in
    full) [ $# -eq 0 ] || { echo "full takes no problems" >&2; exit 2; } ;;
    quick) [ $# -gt 0 ] || { echo "quick needs at least one problem" >&2; exit 2; }
           for p in "$@"; do [[ $p =~ ^[A-Za-z0-9_-]+$ ]] || { echo "bad problem name: $p" >&2; exit 2; }; done ;;
    *) echo "unknown suite $SUITE" >&2; exit 2 ;;
esac
# Tests left out, by exact name: HydroWaveConvergence is slow and has its own
# workflow; RadMatterCoupling* are excluded by the Azure GPU pipelines too.
SKIP=(HydroWaveConvergence RadMatterCoupling RadMatterCouplingRSLA)
JOBS=${SPUR_CPUS_ON_NODE:-$(nproc)}
STAGE=${CI_STAGE:-all}
SRC=${CI_SRC:-/src} BUILD=${CI_BUILD:-/tmp/build}

# Tests write next to the sources.
mkdir -p "$SRC/tests" /artifacts

case $BACKEND in
    cpu)  GPU=() ;;
    cuda) GPU=(-DAMReX_GPU_BACKEND=CUDA -DAMReX_CUDA_ARCH=12.0
               -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++)") ;;
    rocm) GPU=(-DAMReX_GPU_BACKEND=HIP -DAMReX_AMD_ARCH=gfx90a
               -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang
               -DCMAKE_CXX_COMPILER=/opt/rocm/lib/llvm/bin/clang++)
          export LDFLAGS="-lopen-pal" ;;  # as hip.yml: Open MPI under clang
    *) echo "unknown backend $BACKEND" >&2; exit 2 ;;
esac

echo "== $BACKEND $SUITE $STAGE on $(hostname -s), $JOBS CPUs"
QUICK_TESTS=$BUILD/quick-tests.txt  # written by the build stage, read by the test stage

if [ "$STAGE" != test ]; then
    CACHE=()
    if [ -n "${CI_CACHE:-}" ] && command -v ccache >/dev/null; then
        # One cache per backend. Paths are made relative to the run's directory
        # (which holds both src/ and build/), so runs share cache entries.
        export CCACHE_DIR=$CI_CACHE/ccache-$BACKEND CCACHE_BASEDIR=$(dirname "$SRC") CCACHE_NOHASHDIR=1
        # Identify compilers by content, not mtime: each pinned image has new
        # mtimes, but usually the same compilers.
        export CCACHE_MAXSIZE=20G CCACHE_COMPRESS=1 CCACHE_COMPILERCHECK=content
        mkdir -p "$CCACHE_DIR" && ccache --zero-stats >/dev/null
        CACHE=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
               -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache)
    fi
    cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 \
        -DAMReX_SPACEDIM=3 "${GPU[@]}" "${CACHE[@]}" 2>&1 | tee /artifacts/configure.log
    TARGETS=()
    if [ "$SUITE" = quick ]; then
        # Keep the problems that define a target in this configuration (some are
        # 1D or 2D only), and list their tests as CMake generated them.
        : > "$QUICK_TESTS"
        for p in "$@"; do
            if ! ninja -C "$BUILD" -t query "$p" >/dev/null 2>&1; then
                echo "== $p: no target in this configuration (probably 1D or 2D only); skipped"
                continue
            fi
            TARGETS+=("$p")
            if [ -d "$BUILD/src/problems/$p" ]; then
                (cd "$BUILD/src/problems/$p" && ctest --show-only=json-v1) \
                    | python3 -c 'import json, sys; sys.stdout.writelines(t["name"] + "\n" for t in json.load(sys.stdin)["tests"])' \
                    >> "$QUICK_TESTS"
            fi
        done
        if [ ${#TARGETS[@]} -eq 0 ]; then
            echo "== none of the changed problems builds in 3D; nothing to do"
            exit 0
        fi
        echo "== building: ${TARGETS[*]}"
        TARGETS=(--target "${TARGETS[@]}")
    fi
    cmake --build "$BUILD" --parallel "$JOBS" "${TARGETS[@]}" 2>&1 | tee /artifacts/build.log
    [ ${#CACHE[@]} -eq 0 ] || ccache --show-stats 2>&1 | tee /artifacts/ccache-stats.log
fi

status=0
if [ "$STAGE" != build ]; then
    case $BACKEND in
        cuda) nvidia-smi -L ;;
        rocm) rocminfo | grep -m1 -E "Name: +gfx" ;;
    esac
    if [ "$SUITE" = full ]; then
        KEEP="not ${SKIP[0]}"; for t in "${SKIP[@]:1}"; do KEEP+=" and not $t"; done
        (cd "$BUILD" && canary run --output-on-failure --workers=1 -k "$KEEP" .) 2>&1 | tee /artifacts/canary.log || status=$?
    else
        TESTS=()
        while read -r t; do
            [ -n "$t" ] || continue
            [[ " ${SKIP[*]} " == *" $t "* ]] && { echo "== $t: skipped"; continue; }
            TESTS+=("$t")
        done < <(sort -u "$QUICK_TESTS" 2>/dev/null)
        if [ ${#TESTS[@]} -eq 0 ]; then
            echo "== no tests to run for the changed problems"
        else
            regex="^($(printf '%s\n' "${TESTS[@]}" | sed 's/\./\\./g' | paste -sd'|' -))\$"
            echo "== running: ${TESTS[*]}"
            (cd "$BUILD" && ctest -R "$regex" --output-on-failure) 2>&1 | tee /artifacts/ctest.log || status=$?
        fi
    fi
    cp -r "$SRC/tests" /artifacts/test-output 2>/dev/null || true
    # Each test's own stdout/stderr (canary-out.txt etc.), in canary's layout.
    mkdir -p /artifacts/test-logs
    (cd "$BUILD" && find . -name 'canary-*.txt' -print0 | tar --null -cf - -T - | tar -xf - -C /artifacts/test-logs) || true
fi
exit $status
