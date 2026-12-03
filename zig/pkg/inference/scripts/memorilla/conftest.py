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

"""Session fixtures for the Gemmarilla Phase 0 tests: tiny random-weight
EmbeddingGemma 2 / Gemma 4 models (local tokenizers and configs only), tiny
Memorilla-Data splits and their pooled vector store."""

from pathlib import Path

import pytest

TINY_SPLITS = "enwiki/train,enwiki/validation,narrativeqa/test"


def _sources():
    import gemma_soft_memory

    assets = gemma_soft_memory.default_assets()
    needed = (
        assets["encoder"] / "tokenizer.json",
        assets["encoder"] / "config.json",
        assets["decoder"] / "tokenizer.json",
        assets["decoder"] / "config.json",
        assets["decoder"] / "chat_template.jinja",
        assets["upstream_source"] / "memorilla" / "memory.py",
    )
    return assets, [str(p) for p in needed if not p.exists()]


@pytest.fixture(scope="session")
def tiny_assets(tmp_path_factory):
    """Tiny encoder and decoder directories, tiny data root, upstream path."""
    import tiny_gemma_fixtures as tiny

    assets, missing = _sources()
    if missing:
        pytest.skip(f"local tokenizer/config/upstream sources missing: {missing}")
    root = tmp_path_factory.mktemp("tiny-gemma")
    return {
        "root": root,
        "encoder": tiny.tiny_encoder(root / "encoder", assets["encoder"]),
        "decoder": tiny.tiny_decoder(root / "decoder", assets["decoder"]),
        "data": tiny.tiny_memorilla_data(root / "data"),
        "upstream": Path(assets["upstream_source"]),
    }


def precompute_args(assets, store, *extra):
    import gemma_soft_memory

    return gemma_soft_memory.build_parser().parse_args(
        [
            "precompute",
            "--device",
            "cpu",
            "--encoder",
            str(assets["encoder"]),
            "--data-root",
            str(assets["data"]),
            "--vector-store",
            str(store),
            "--splits",
            TINY_SPLITS,
            "--batch-tokens",
            "2048",
            "--max-batch",
            "16",
            *extra,
        ]
    )


@pytest.fixture(scope="session")
def tiny_store(tiny_assets):
    """The pooled vector store of the tiny splits (one CPU process)."""
    import gemma_soft_memory

    store = tiny_assets["root"] / "store"
    gemma_soft_memory.precompute(precompute_args(tiny_assets, store))
    return store


@pytest.fixture(scope="session")
def tiny_benchmarks(tiny_assets):
    """Tiny Stage 3 benchmark data root and its pooled vector store."""
    import gemma_soft_memory
    import tiny_gemma_fixtures as tiny

    root = tiny_assets["root"] / "benchmarks"
    data = tiny.tiny_benchmark_data(root / "data")
    store = root / "store"
    splits = ",".join(
        [
            "enwiki/train",
            "enwiki/validation",
            *(f"{c}/{s}" for c, ss in tiny.BENCHMARK_SPLITS.items() for s in ss),
        ]
    )
    args = gemma_soft_memory.build_parser().parse_args(
        [
            "precompute",
            "--device",
            "cpu",
            "--encoder",
            str(tiny_assets["encoder"]),
            "--data-root",
            str(data),
            "--vector-store",
            str(store),
            "--splits",
            splits,
            "--batch-tokens",
            "4096",
            "--max-batch",
            "32",
        ]
    )
    gemma_soft_memory.precompute(args)
    return {"data": data, "store": store, "root": root}
