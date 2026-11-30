#!/bin/bash
# Runs inside a symphony-lite container: /src is the checkout (read-only) and
# /artifacts is kept after the job. Configures, builds and runs the test suite
# for one backend.
#
#   build_and_test.sh <cpu|cuda|rocm> [canary arguments...]
set -euo pipefail
BACKEND=$1; shift
JOBS=${SPUR_CPUS_ON_NODE:-$(nproc)}
SRC=/tmp/src BUILD=/tmp/build

# Tests write next to the sources, so work on a writable copy. Plain cp -R:
# in the rootless container the host group is unmapped and ACLs can't be set,
# so cp -a fails; the mode bits and symlinks are kept either way.
cp -R /src "$SRC"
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

echo "== $BACKEND on $(hostname -s), $JOBS CPUs"
case $BACKEND in
    cuda) nvidia-smi -L ;;
    rocm) rocminfo | grep -m1 -E "Name: +gfx" ;;
esac

status=0
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 "${GPU[@]}" \
    2>&1 | tee /artifacts/configure.log
cmake --build "$BUILD" --parallel "$JOBS" 2>&1 | tee /artifacts/build.log
(cd "$BUILD" && canary run --output-on-failure --workers=1 "$@" .) 2>&1 | tee /artifacts/canary.log || status=$?
cp -r "$SRC/tests" /artifacts/test-output 2>/dev/null || true
exit $status
