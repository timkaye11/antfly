#!/usr/bin/env bash
# Copyright 2026 Antfly, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Regenerate the shared tile source and the SM 12.1 Memorilla standalone image.
set -euo pipefail
cd "$(dirname "$0")/.."
zig build tile-kernel-codegen -- --write
python3 scripts/regen_cuda_standalone.py --family memorilla --write "$@"
