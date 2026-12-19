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

import gemma_semantic as sem
import pytest
import torch


def example():
    return {
        "source": "triviaqa",
        "question": "Where is Porto?",
        "answer": "Portugal",
        "kind": "original",
        "name": "porto",
        "documents": [
            "Madrid is in Spain.",
            "Porto is in PORTUGAL.",
            "Porto is a city.",
        ],
    }


def test_remove_support_keeps_vectors_and_question_aligned():
    r = example()
    x = torch.arange(4)[:, None]
    missing, subset = sem.remove_support(r, x)
    assert missing["answer"] is None
    assert missing["question"] == r["question"]
    assert missing["documents"] == r["documents"][::2]
    assert subset[:, 0].tolist() == [0, 1, 3]
    assert sem.remove_support({**r, "answer": "Lisbon"}, x) is None
    assert sem.remove_support({**r, "documents": ["Portugal"] * 3}, x) is None


def test_labels_are_not_used_in_verification():
    r = example()
    p = {
        "index": 0,
        "doc": 1,
        "start": 2,
        "end": 3,
        "answer": "PORTUGAL",
        "offset": 12,
        "margin": 1,
        "similarity": 0.9,
    }
    r["proposals"] = [p]
    t = torch.arange(4)[:, None].expand(-1, 1024)
    h = sem.representation(p, t, torch.zeros(4), torch.zeros(4))
    assert h[0] == 2 and h[-1] == 1.5
    x, idx, y, categories = sem.matrix([r], h[None])
    assert (idx, y.tolist(), categories) == ([0], [1], ["positive"])
    del r["answer"], r["kind"]
    unlabeled = sem.matrix([r], h[None], labels=False)
    torch.testing.assert_close(unlabeled[0], x)
    for mode in sem.MODES:
        model = sem.Verifier(mode).eval()
        score = sem.rank([r], unlabeled, model)[0][0]["score"]
        other = x.clone()
        other[:, 13:] += 1
        assert (score == model(other).item()) == (mode != "semantic")


def test_weights_and_constraints():
    categories = ["positive", "positive", "original", "removed", "rotated"]
    assert (sem.weights(categories) / len(categories)).tolist() == pytest.approx(
        [0.25, 0.25, 0.3, 0.15, 0.05]
    )
    r = example()
    neg = {**r, "answer": None}
    rows = [r, {**neg, "kind": "removed"}, {**neg, "kind": "rotated"}]
    choices = [[{"score": score, "answer": "Portugal"}] for score in [1, 0.8, 0.6]]
    result = sem.calibrate(rows, choices)
    assert result["threshold"] == 1 and result["hits"] == 1
    assert not any(result["false_rates"].values())
    assert sem.decision([*choices[0], {"answer": "Spain", "score": 1}], 1) == (
        None,
        "conflict",
    )


def test_controlled_missing_counts_and_abstentions():
    r = {"answer": None, "predictions": {"semantic": "Portugal", "strict": None}}
    s = sem.stats([r])
    assert s["strict"]["abstain"] == 1 and s["strict"]["precision"] is None
    assert s["semantic"]["wrong"] == 1


def test_bad_head_rejected_before_inference(tmp_path):
    (tmp_path / "span-head.safetensors").write_bytes(b"wrong head")
    (tmp_path / "freeze.json").write_text(
        json.dumps({"schema": sem.SCHEMA, "head_sha256": "0" * 64})
    )
    with pytest.raises(ValueError, match="wrong verifier"):
        sem.restore(tmp_path, tmp_path)


def test_reference_stage_counts():
    row = example()
    a = {
        **row,
        "proposals": [{"doc": 0, "answer": "Spain"}, {"doc": 2, "answer": "Porto"}],
    }
    b = {
        **row,
        "proposals": [{"doc": 1, "answer": "Porto"}, {"doc": 2, "answer": "city"}],
    }
    c = {
        **row,
        "proposals": [{"doc": 1, "answer": "PORTUGAL"}, {"doc": 0, "answer": "Spain"}],
    }
    assert sem.candidate_recall(
        [a, b, c, {**a, "kind": "removed", "answer": None}]
    ) == {
        "rows": 3,
        "any_doc": 3,
        "proposed_doc": 2,
        "proposed": 1,
    }


def test_top_answers_preserves_rank_of_a_rejected_fragment():
    class Chars:
        def encode(self, text):
            return list(text)

        def decode(self, ids):
            return "".join(ids)

    starts = torch.tensor([4.0, -5.0, -5.0, 3.0])
    ends = torch.tensor([4.0, 0.0, -5.0, 3.0])
    answers = list(sem.top_answers(Chars(), "AB C", starts, ends, 3))
    # "A" is highest, but is a fragment. Cross-token spans still consume a rank.
    assert answers == [None, "AB C", "C"]
