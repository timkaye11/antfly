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


"""Matched comparison, regression gate and literal-answer guards."""

from types import SimpleNamespace

import gemma_copy_study as study
import pytest
import torch


@pytest.mark.parametrize(
    ("answer", "present"),
    [
        ("1,765", True),
        ("765", False),
        ("1", False),
        ("2022", False),
        ("11", False),
        ("12.5", True),
        ("12", False),
        ("Ber", False),
        ("Berlin", True),
        ("berlin", False),
        ("", False),
        ("Åre", True),
        ("re", False),
        ("1,76", False),
    ],
)
def test_supported(answer, present):
    text = "Berliner in Berlin, Åre. 1,765 residents on 2022-11-30. Avg 12.5."
    assert study.supported(text, answer) == present


def example(margin, soft, always, answer):
    return {
        "soft": soft,
        "always": always,
        "answer": answer,
        "reader": "reader",
        "gated": always if margin >= 0 else soft,
        "record": {
            "window_text": "Travel to Berlin.",
            "open": margin >= 0,
            "margin": margin,
        },
        "features": [margin] + [0] * 7,
    }


def test_fit_learns_to_reverse_span_gate_without_answer_feature():
    win = example(-1, "Rome", "Berlin", "Berlin")
    loss = example(1, "Lisbon", "Berlin", "Lisbon")
    gate = study.fit_gain([win, loss], "head")
    assert study.decisions(win, gate)["gain"] == "Berlin"
    assert study.decisions(loss, gate)["gain"] == "Lisbon"
    assert study.decisions(win, None)["required"] == "UNKNOWN"
    assert study.decisions(loss, None)["required"] == "Berlin"  # lexical, not semantic
    assert (
        study.decisions(example(1, "Rome", "Paris", "Berlin"), None)["required"]
        == "UNKNOWN"
    )
    with pytest.raises(ValueError, match="reader mismatch"):
        study.use_window(gate, dict(win, reader="other"))
    with pytest.raises(ValueError, match="gate mismatch"):
        study.decisions(dict(win, gated="Berlin"), None)
    with pytest.raises(ValueError, match="calibration"):
        study.fit_gain([dict(win, features=[float("nan")] * 8)], "head")


def test_inputs_single_and_multiple_documents():
    r = {
        "document": 0,
        "margin": 2,
        "token_start": 2,
        "token_end": 5,
        "window_ids": [7] * 10,
        "span_text": "T32",
    }
    x = torch.tensor([[1, 0], [1, 0], [0, 1]])
    assert study.gate_inputs(r, x[:2]) == [2, 1, 0, 1, 3, 10, 1, 1]
    assert study.gate_inputs(r, x) == [2, 1, 1, 1, 3, 10, 1, 0]


def test_synthetic_sources_and_missing_questions():
    cases = list(study.contrasts(9876, 160, challenge=True))
    assert sum(c["kind"] == "negative" for c in cases) == 32
    assert {r["field"] for r in cases} == {
        "supervisor",
        "box count",
        "shipment date",
        "tracking number",
    }
    for row in cases:
        site = row["question"].split()[-1][:-1]
        if row["kind"] == "negative":
            assert row["answer"] == "UNKNOWN" and all(
                site not in d for d in row["documents"]
            )
        else:
            assert any(site in d and row["answer"] in d for d in row["documents"])


def test_consensus_and_paired_changes():
    src = [
        {"source": "drop", "answer": "1,765, 1,765"},
        {"source": "drop", "answer": "4, 5"},
        {"source": "squad_v2", "answer": "a, b"},
    ]
    assert [r["answer"] for r in study.unambiguous(src)] == ["1,765", "a, b"]
    assert src[0]["answer"] == "1,765, 1,765"
    rows = [
        example(-1, "Rome", "Berlin", "Berlin"),
        example(1, "Paris", "Berlin", "Paris"),
    ]
    score = study.metrics(rows)
    assert score["always"]["wins"] == score["always"]["losses"] == 1
    assert score["required"]["unknown"] == 1
    assert score["gated"]["em"] == 0


def test_freeze_rejects_overlap(tmp_path):
    for path in ("cache/train", "cache/calibration", "second"):
        (tmp_path / path).mkdir(parents=True)
    for path in (
        "cache/train/index.jsonl",
        "cache/calibration/index.jsonl",
        "second/gate.jsonl",
    ):
        study.write_rows(tmp_path / path, [{"name": "same"}])
    with pytest.raises(ValueError, match="overlap"):
        study.freeze(SimpleNamespace(work=tmp_path))


@pytest.mark.parametrize("margin", [-0.858, 0.0])
def test_required_declines_when_null_ties_or_beats_an_accepted_span(margin):
    row = example(1, "Lisbon", "Berlin", "UNKNOWN")
    row["record"]["margin"] = margin
    outputs = study.decisions(row, None)
    assert outputs["verbatim"] == "Berlin"
    assert outputs["required"] == "UNKNOWN"


def test_dual_features_keep_normalized_channels_in_order(monkeypatch):
    from gemma_span_copy import features

    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=16)
            self.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(16))
            self.norm = torch.nn.Identity()

        def forward(self, input_ids, attention_mask):
            x = torch.nn.functional.one_hot(input_ids, 512).float()
            self.layers[15](3 * x)
            self.norm(4 * torch.roll(x, 1, -1))

    tok = SimpleNamespace(eos_id=lambda: 1, pad_id=lambda: 0)
    m = Text()
    x = features(m, tok, [([2, 4], [[7, 8], [9]])], 2, dual=True)
    assert x.shape == (3, 1024)
    final, tap = x.chunk(2, dim=1)
    assert final.argmax(1).tolist() == [8, 9, 10]
    assert tap.argmax(1).tolist() == [7, 8, 9]
    assert final.sum().item() == 3 and tap.sum().item() == 3
    assert not m.layers[15]._forward_hooks and not m.norm._forward_hooks


def test_rotated_collections_keep_query_vector_and_skip_visible_answer(
    tmp_path, monkeypatch
):
    cases = [
        {"source": "triviaqa", "name": "a", "documents": ["Alpha"], "answer": "Alpha"},
        {"source": "triviaqa", "name": "b", "documents": ["Beta"], "answer": "Beta"},
        {
            "source": "triviaqa",
            "name": "c",
            "documents": ["Gamma and Alpha"],
            "answer": "Alpha",
        },
    ]
    vectors = [torch.tensor([[i], [10 + i]]) for i in range(3)]
    monkeypatch.setattr(study, "load_inputs", lambda *_: (cases, vectors))

    def predict(encoder, head, rows, xs):
        assert [r["documents"] for r in rows] == [
            cases[1]["documents"],
            cases[2]["documents"],
        ]
        assert [x.tolist() for x in xs] == [[[0], [11]], [[1], [12]]]
        return [{"open": True, "margin": -1}] * 2

    monkeypatch.setattr(study.g, "predict", predict)
    for run in ("first", "second"):
        (tmp_path / run).mkdir()
        study.write_rows(
            tmp_path / run / "dev.jsonl",
            [{"name": c["name"], "record": {"open": True, "margin": 1}} for c in cases],
        )
    study.controls(SimpleNamespace(work=tmp_path, encoder="unused", first="unused"))
    for run in ("first", "second"):
        rows = study.read_rows(tmp_path / run / "control.jsonl")
        assert [(r["name"], r["other"]) for r in rows] == [("a", "b"), ("b", "c")]
