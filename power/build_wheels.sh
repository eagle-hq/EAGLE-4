#!/bin/bash
# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

# Builds the three wheels that install.sh takes from wheels/, on RHEL 10 for Power. xgrammar 0.2.8 and the vLLM
# engine with the plugin hooks of EAGLE-4 are on no index for ppc64le, and the harness is built from this checkout.
# The script follows the engine's own docker/build_vllm_ppc64le.sh, with torch and every other dependency taken as a
# wheel from IBM's index or from PyPI.
#
# usage: build_wheels.sh [engine source folder] [output folder] [environment folder]
#   engine source folder   the vLLM source at the tag below, unchanged. Without it the script clones the tag
#   output folder          wheels/ beside this script unless given
#   environment folder     a new Python environment for the build, /opt/vllm-build unless given
#
# numactl-devel, protobuf-devel and protobuf-compiler are in the CodeReady Builder repository of RHEL 10.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${2:-$HERE/wheels}; ENVIRONMENT=${3:-/opt/vllm-build}
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd)
IBM_INDEX=https://wheels.developerfirst.ibm.com/ppc64le/linux/+simple/
ENGINE_REPOSITORY=https://github.com/eagle-hq/vllm
ENGINE_TAG=archive/eagle-v0.1.4
ENGINE_VERSION=0.32.0rc1.dev283+eagle.5.cpu
XGRAMMAR_VERSION=0.2.8          # the pin of the engine's requirements/common.txt
POWER_FLAGS="-mcpu=power10 -mtune=power10"

dnf -y --setopt=install_weak_deps=False install python3.12 python3-pip python3-devel gcc gcc-c++ make cmake git \
  ninja-build pkgconf-pkg-config libatomic openssl-devel zlib-ng-compat-devel openblas-devel numactl-devel \
  protobuf-devel protobuf-compiler

WORK=$(mktemp -d)
if [ -n "${1:-}" ]; then
  ENGINE=$(cd "$1" && pwd)
else
  ENGINE=$WORK/vllm
  git clone --depth 1 --branch $ENGINE_TAG $ENGINE_REPOSITORY "$ENGINE"
fi

python3.12 -m venv "$ENVIRONMENT"
. "$ENVIRONMENT/bin/activate"
python -m pip install --quiet --upgrade pip uv
export UV_EXTRA_INDEX_URL=$IBM_INDEX UV_INDEX_STRATEGY=unsafe-best-match

# The engine's requirements without xgrammar, wheels only, so that a package without a wheel for ppc64le fails by name.
cp -r "$ENGINE/requirements" "$WORK/requirements" && sed -i '/^xgrammar/d' "$WORK/requirements/common.txt"
uv pip install --only-binary :all: -r "$WORK/requirements/build/cpu.txt" -r "$WORK/requirements/cpu.txt"

# xgrammar from its tag, with the flags of the engine's build script.
uv pip install "scikit-build-core==0.11.6" "pyproject-metadata<0.8" pathspec packaging distro setuptools_scm cmake \
  ninja pybind11 nanobind
uv pip install apache-tvm-ffi==0.1.12 --no-build-isolation
git clone --depth 1 --branch v$XGRAMMAR_VERSION --recurse-submodules https://github.com/mlc-ai/xgrammar "$WORK/xgrammar"
(
  export CFLAGS="-fno-lto -mcpu=power9" CXXFLAGS="-fno-lto -mcpu=power9" LDFLAGS="-fno-lto"
  cd "$WORK/xgrammar" && cp cmake/config.cmake . &&
    SETUPTOOLS_SCM_PRETEND_VERSION=$XGRAMMAR_VERSION uv build --wheel --out-dir "$OUT" --no-build-isolation
)
uv pip install "$OUT"/xgrammar-*.whl

# The engine for CPU. Its cmake fetches oneDNN v3.13 from GitHub, or takes the folder named in
# FETCHCONTENT_SOURCE_DIR_ONEDNN when the build host has no network.
(
  export CFLAGS="$POWER_FLAGS" CXXFLAGS="$POWER_FLAGS" DNNL_ARCH_OPT_FLAGS="$POWER_FLAGS"
  export VLLM_TARGET_DEVICE=cpu VLLM_VERSION_OVERRIDE=$ENGINE_VERSION SETUPTOOLS_SCM_PRETEND_VERSION=$ENGINE_VERSION
  cd "$ENGINE" && uv build --wheel --out-dir "$OUT" --no-build-isolation
)

# The harness of this checkout, a wheel without compiled code.
uv build --wheel --out-dir "$OUT" "$HERE/.."
ls -l "$OUT"
