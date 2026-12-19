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

from types import SimpleNamespace

import gemma_chunk_scale as scale
import pytest


def test_detects_shortened_or_reordered_rag_prompt():
    class Tokens:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return SimpleNamespace(ids=list(text.encode()))

    row = {"question": "Where?", "name": "test"}
    text = "<bos><|turn>system\nYou are a helpful assistant.<turn|>\n<|turn>user\nA\n\nB\n\nWhere?<turn|>\n<|turn>model\n"
    result = {
        "first_us": 5,
        "total_us": 10,
        "prompt_ids": list(text.encode()),
        "generated_ids": [123, 106],
    }
    scale.validate(Tokens(), {"suffix": ""}, row, ["A", "B"], "rag", result)
    for docs in [["A"], ["B", "A"]]:
        with pytest.raises(ValueError, match="token mismatch"):
            scale.validate(Tokens(), {"suffix": ""}, row, docs, "rag", result)


def test_score_rejects_missing_duplicate_and_unmatched_trials():
    ranks = [{"index": i, "name": str(i), "order": list(range(50))} for i in [-1, 0]]
    rows = [
        {
            "name": "0",
            "mode": mode,
            "size": size,
            "ms": 10 if mode == "rag" else 5,
            "first_ms": 4,
            "gate": False if mode == "copy" else None,
            "prompt_tokens": 128,
            "reference": "Tokyo",
            "answer": "Tokyo",
            "tokens": [123, 106],
            "block": 1024,
            "window": [7],
            "document": 0,
        }
        for size in scale.SIZES
        for mode in scale.MODES
    ]
    report = scale.summarize(rows, ranks, 1)
    assert report["sizes"][50]["copy"]["rag_ratio"] == 2
    for invalid in [
        rows[:-1],
        rows + [rows[0]],
        [*rows[:-1], {**rows[-1], "window": [8]}],
        [*rows[:-1], {**rows[-1], "tokens": [888, 106]}],
    ]:
        with pytest.raises(ValueError):
            scale.summarize(invalid, ranks, 1)
