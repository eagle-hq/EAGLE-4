#!/bin/bash
# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

# Installs EAGLE-4 for vLLM on IBM Power (ppc64le, RHEL 10, Python 3.12, CPU only) into a Python environment.
#
# Every Python package comes as a wheel, from IBM's index for Power or from PyPI. Three packages are on neither
# index for ppc64le and come from wheels/, where build_wheels.sh puts them. They are the vLLM engine build that
# carries the plugin hooks of EAGLE-4, xgrammar 0.2.8, which that engine pins, and the EAGLE-4 harness of this
# checkout.
#
# usage: install.sh [environment folder]     /opt/vllm unless given. Run it as a user who may install packages.
#   WHEELS   the folder with the three wheels, wheels/ beside this script unless set
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ENVIRONMENT=${1:-/opt/vllm}
WHEELS=${WHEELS:-$HERE/wheels}
IBM_INDEX=https://wheels.developerfirst.ibm.com/ppc64le/linux/+simple/
# The version on IBM's index. The harness imports triton and launches none of its kernels on a CPU.
TRITON_VERSION=3.7.1

[ "$(uname -m)" = ppc64le ] || { echo "this package is built for ppc64le, this machine is $(uname -m)"; exit 1; }

# python3-devel, the compiler and openssl serve the kernels that torch compiles for the model at each start,
# where torch calls the openssl program for a checksum. numactl-libs and protobuf are the two system libraries that
# the engine's CPU extension links.
dnf -y install python3.12 python3-pip python3-devel gcc gcc-c++ openssl numactl-libs protobuf
# tcmalloc, which the engine's image for Power preloads and serve.sh preloads where it is installed. The package is
# in EPEL, and the install goes on without it on a machine that has no such repository.
dnf -y install gperftools-libs || echo "gperftools-libs is in no enabled repository, the servers run without tcmalloc"

python3.12 -m venv "$ENVIRONMENT"
. "$ENVIRONMENT/bin/activate"
python -m pip install --quiet --upgrade pip uv
uv pip install --only-binary :all: --extra-index-url "$IBM_INDEX" --index-strategy unsafe-best-match \
  "$WHEELS"/vllm-*.whl "$WHEELS"/xgrammar-*.whl "$WHEELS"/eagle_harness-*.whl \
  "triton==$TRITON_VERSION" pandas

python - <<'PY'
from importlib.metadata import version

from vllm.platforms import current_platform

print(*(f"{name} {version(name)}" for name in ("torch", "vllm", "xgrammar", "triton", "eagle-harness")), sep=" | ")
print("platform", current_platform.device_type)
PY
eagle-harness-check
echo "installed into $ENVIRONMENT"
