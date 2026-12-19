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

import gemma_rerank as multi
import pytest
import torch


def test_top_five_stable_inclusive_spans_exclude_null_and_adjacent_documents():
    logits = torch.tensor([90.0, 100.0, 1.0, 1.0, 1.0, 200.0])
    top = list(multi.ev.candidates(logits, logits, 1, 4, 5))
    assert top[0] == multi.ev.span.best_span(logits, logits, [(1, 4)], 30)
    assert [(a, b) for a, b, _, _ in top] == [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3)]
    assert all((score, null) == (2.0, 180.0) for _, _, score, null in top)
    assert list(multi.ev.candidates(logits, logits, 1, 2, 5)) == top[:1]
    with pytest.raises(ValueError):
        list(multi.ev.candidates(logits, logits, 1, 6, 5))


def test_long_spans_and_lower_triangular_indices_never_enter_top_k():
    start = torch.zeros(50)
    end = torch.zeros(50)
    start[2] = end[35] = 10
    start[42] = end[1] = 11
    for a, b, score, _ in multi.ev.candidates(start, end, 0, 49, 5):
        assert 0 <= b - a < 30
        assert score <= 11


def test_only_distinct_passage_winners_can_conflict():
    ranked = [
        {"answer": "Paris. Boston", "doc": 0, "score": 8.0},
        {"answer": "Lisbon", "doc": 0, "score": 7.0},
        {"answer": "Portugal", "doc": 0, "score": 6.0},
        {"answer": "Rome", "doc": 1, "score": 5.0},
    ]
    chosen = multi.winners(ranked)
    assert chosen == [ranked[1], ranked[-1]]
    assert multi.sem.decision(chosen, 5.0) == (None, "conflict")
    assert multi.sem.decision(chosen, 6.0) == ("Lisbon", "supported")
    assert multi.sem.decision(chosen, 8.0) == (None, "insufficient")
    assert multi.sem.decision(multi.winners(ranked[:1]), 0.0) == (None, "fragment")


def test_reranker_keeps_context_aligned_when_dropping_fragments():
    p = {
        "doc": 0,
        "start": 0,
        "end": 1,
        "answer": "Berlin",
        "offset": 0,
        "similarity": 0.9,
        "margin": 1.0,
        "confidence": [0.0] * 4,
    }
    r = {
        "question": "Where?",
        "documents": ["Berlin"],
        "proposals": [
            {**p, "index": 0, "rank": 1, "gap": 0.0, "answer": "Ber"},
            {**p, "index": 1, "rank": 2, "gap": 0.7},
        ],
    }
    x, indices, _, _ = multi.matrix([r], torch.arange(2)[:, None].expand(-1, 2048))
    assert indices == [1]
    assert x[0, 13:15].tolist() == pytest.approx([2, 0.7])
    assert torch.all(x[0, 15:] == 1.0)
    for mode in multi.MODES:
        assert multi.sem.Verifier(mode, extra=2)(x).shape == (1,)
