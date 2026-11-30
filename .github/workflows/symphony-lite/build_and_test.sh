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
#   build_and_test.sh <cpu|cuda|rocm> [canary arguments...]
set -euo pipefail
BACKEND=$1; shift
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

echo "== $BACKEND $STAGE on $(hostname -s), $JOBS CPUs"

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
    cmake --build "$BUILD" --parallel "$JOBS" 2>&1 | tee /artifacts/build.log
    [ ${#CACHE[@]} -eq 0 ] || ccache --show-stats 2>&1 | tee /artifacts/ccache-stats.log
fi

status=0
if [ "$STAGE" != build ]; then
    case $BACKEND in
        cuda) nvidia-smi -L ;;
        rocm) rocminfo | grep -m1 -E "Name: +gfx" ;;
    esac
    (cd "$BUILD" && canary run --output-on-failure --workers=1 "$@" .) 2>&1 | tee /artifacts/canary.log || status=$?
    cp -r "$SRC/tests" /artifacts/test-output 2>/dev/null || true
    # Each test's own stdout/stderr (canary-out.txt etc.), in canary's layout.
    mkdir -p /artifacts/test-logs
    (cd "$BUILD" && find . -name 'canary-*.txt' -print0 | tar --null -cf - -T - | tar -xf - -C /artifacts/test-logs) || true
fi
exit $status
