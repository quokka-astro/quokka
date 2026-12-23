# Build and test environment for Quokka CI jobs on the symphony-lite GPU hosts
# (moth, magpie). Built twice by symphony-lite-images.yml:
#   ci-cpu:  BASE=ubuntu:24.04 (also the base of the HIP image, which gets the
#            host's ROCm mounted at run time)
#   ci-cuda: BASE=nvidia/cuda:13.5.0-devel-ubuntu24.04
# Jobs run as root of a user namespace with no capabilities, offline, with
# HTTPS through a proxy, so everything a build needs is installed here.
ARG BASE=ubuntu:24.04
FROM ${BASE}
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gcc-13 g++-13 cmake ninja-build ccache git ca-certificates pkg-config \
        python3-dev python3-venv python3-numpy python3-matplotlib python3-h5py python3-pip \
        libopenmpi-dev openmpi-bin libhdf5-mpi-dev \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv --system-site-packages /opt/canary \
    && /opt/canary/bin/pip install --no-cache-dir canary-wm==25.10.7 cxxfilt
# Root inside the container is an unprivileged user outside it. Open MPI's
# single-copy transport needs ptrace capabilities the job does not have.
ENV PATH=/opt/canary/bin:${PATH} \
    OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
    OMPI_MCA_btl_vader_single_copy_mechanism=none
