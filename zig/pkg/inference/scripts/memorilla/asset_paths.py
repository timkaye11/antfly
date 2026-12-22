#!/usr/bin/env python3
# Copyright 2026 Antfly, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared local asset layout for the memory readers and offline tests."""

import os
from pathlib import Path

ASSET_ROOT_ENV = "MEMORILLA_ASSET_ROOT"
DEFAULT_ROOT = Path(__file__).resolve().parents[5] / ".benchmark-assets/memorilla"
ASSET_LAYOUT = {
    "encoder": "models/embeddinggemma2",
    "decoder": "models/gemma-4-e4b-it",
    "upstream_source": "upstream",
    "data_root": "data/memorilla-data",
    "vector_store": "vectors/embeddinggemma2-768",
    "scorer": "models/qwen3-embedding-4b",
}


def asset_root(environ=None):
    env = os.environ if environ is None else environ
    return Path(env.get(ASSET_ROOT_ENV) or DEFAULT_ROOT)


def default_assets(environ=None):
    root = asset_root(environ)
    return {key: root / relative for key, relative in ASSET_LAYOUT.items()}
