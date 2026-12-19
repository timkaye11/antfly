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

import json

import gemma_native_qa as qa
import pytest


def test_same_shortlist_in_source_order(tmp_path):
    path = tmp_path / "sample.jsonl"
    row = {
        "kind": "original",
        "question": "Who?\u0085",
        "documents": ["A", "B", "C"],
        "proposals": [{"doc": 2}, {"doc": 0}],
    }
    path.write_text(json.dumps(row, ensure_ascii=False))
    assert list(qa.sample(path)) == [
        (row, {"question": row["question"], "documents": ["A", "C"]})
    ]
    path.write_text(json.dumps({**row, "proposals": [{"doc": 0}] * 2}))
    with pytest.raises(ValueError, match="retrieval cache"):
        list(qa.sample(path))


def test_coverage_paired_scores_and_reject_incomplete_runs():
    rows = [{"name": i, "source": "qa", "answer": "Berlin"} for i in range(2)]
    good = [
        {
            **r,
            "ms": 2.0,
            "tokens": 1,
            "prompt_tokens": 160,
            "error": None,
            "gate": True,
            "reached_limit": False,
        }
        for r in rows
    ]
    half = [good[0], {**good[1], "answer": "UNKNOWN", "gate": False}]
    result = qa.summarize(rows, {"verified": half, "rag": good, "copy": half})["all"]
    assert result["by_rag_prompt_length"][0]["from"] == 160
    assert result["verified"]["answered"] == 1
    assert result["verified"]["em"] == 50
    assert result["verified"]["answered_em"] == 100
    assert result["copy_minus_rag"]["losses"] == 1
    assert result["copy_minus_rag"]["em"] == -50
    for invalid in [good[:1], good[::-1], [good[0], {**good[1], "error": "failed"}]]:
        with pytest.raises(ValueError):
            qa.summarize(rows, {"copy": invalid})
