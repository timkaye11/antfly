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
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import gemma_evidence as ev
import pytest
import torch


def proposal(doc, text, answer, margin=1.0):
    return {
        "doc": doc,
        "offset": text.encode().index(answer.encode()),
        "answer": answer,
        "margin": margin,
        "similarity": 0.5,
    }


def test_same_sentence_and_entity_coverage():
    text = "Åre held the Lisbon meeting. Rome hosted the workshop."
    p = proposal(0, text, "Rome", 50)
    x = ev.support_features("Which city hosted the Lisbon workshop?", text, p)
    assert x == [16, 0.5, 1, 0.5, 1, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="source mismatch"):
        ev.support_features("Where?", text, {**p, "offset": p["offset"] - 1})


@pytest.mark.parametrize(
    ("part", "valid"),
    [
        ("42", False),
        ("42,001", True),
        ("AB", False),
        ("Åre", True),
        ("re", False),
        ("12", False),
    ],
)
def test_fragment_guard(part, valid):
    text = "AB7 sent 42,001 units to Åre on 2025-12-31."
    assert ev.valid({"documents": [text]}, proposal(0, text, part)) == valid


def test_rerank_and_conflict():
    docs = ["Rome hosted the meeting.", "Berlin hosted the workshop."]
    row = {
        "name": "event",
        "question": "Where was the workshop held?",
        "documents": docs,
        "source": "event",
        "answer": "Berlin",
        "proposals": [proposal(0, docs[0], "Rome", 10), proposal(1, docs[1], "Berlin")],
    }
    model = {"intercept": 0, "weights": [0, 0, 0, 0, 0, 0, 0, 1, 0], "threshold": 1}
    result = ev.compare(row, model)
    assert result["predictions"] == {
        "margin": "Rome",
        "rerank": "Berlin",
        "before_boundary": "Berlin",
        "verified": "Berlin",
    }
    assert result["verified_document"] == 1
    candidates = ev.rank(row, model)
    assert ev.select(candidates, 2) == (None, "insufficient")
    assert ev.select(candidates, 0) == (None, "conflict")
    assert ev.select([], 0) == (None, "fragment")
    candidates[1]["answer"] = "BERLIN"
    assert ev.select(candidates, 0)[1] == "supported"


def test_calibration_requires_negatives_and_rejects_bad_family():
    row = {
        "answer": "London",
        "documents": ["London"],
        "source": "entity",
        "question": "Where?",
        "proposals": [proposal(0, "London", "London")],
    }
    model = {"intercept": 9, "weights": [0] * 9}
    with pytest.raises(ValueError, match="missing calibration"):
        ev.calibrate([[row]], model)
    with pytest.raises(ValueError, match="target missed"):
        ev.calibrate([[row, {**row, "answer": None}]], model)


def test_rotation_preserves_query_and_checks_reference():
    cases = [
        {
            "source": "qa",
            "question": site,
            "name": site,
            "answer": site,
            "documents": [text],
        }
        for site, text in [
            ("Berlin", "Berlin"),
            ("Paris", "Paris"),
            ("Rome", "Rome and PARIS"),
        ]
    ]
    vectors = [torch.tensor([[i], [i + 10]]) for i in range(3)]
    rows = list(ev.rotated(cases, vectors))
    assert [x.tolist() for _, x in rows] == [[[0], [11]], [[2], [10]]]
    assert all(r["answer"] is None for r, _ in rows)


def test_grouped_counterfactuals():
    a = list(ev.groups(341, 4))
    b = list(ev.groups(417, 4, held=True))
    assert a == list(ev.groups(341, 4))
    assert not {x["question"] for x in a} & {x["question"] for x in b}
    for group in (a[:9], b[:9]):
        assert sum(x["answer"] is None for x in group) == 5
        assert sorted(group[0]["documents"]) == sorted(group[1]["documents"])
        assert group[0]["answer"] != group[1]["answer"]


def test_frozen_proposals_reject_modified_file(tmp_path):
    args = SimpleNamespace(work=tmp_path, study=tmp_path)
    (tmp_path / "dual").mkdir()
    head = tmp_path / "dual/span-head.safetensors"
    head.write_bytes(b"test")
    fixture = tmp_path / "fit.jsonl"
    ev.study.write_rows(fixture, [{"name": "one"}])
    ev.freeze_proposals(tmp_path, ev.copy.digest(head))
    assert ev.load_rows(args, "fit") == [{"name": "one"}]
    fixture.write_text("")
    with pytest.raises(ValueError, match="stale proposals"):
        ev.load_rows(args, "fit")


def test_reject_spans_that_bridge_two_records():
    for answer in ("B123. Other records", "Paris\nRome", "Berlin; Munich"):
        assert ev.short_answer({"answer": answer}, "supported") == (
            None,
            "multiple_sentences",
        )
    for answer in ("1,400.50", "B.2", "Paris"):
        choice = {"answer": answer}
        assert ev.short_answer(choice, "supported") == (choice, "supported")
    assert ev.short_answer(None, "conflict") == (None, "conflict")


@pytest.mark.skipif(
    not os.getenv("GEMMARILLA_VERIFIERS"),
    reason="requires native Gemmarilla runner, local encoder and fitted verifier profiles",
)
def test_native_extraction(tmp_path):
    results = Path(os.environ["GEMMARILLA_VERIFIERS"])
    encoder = os.environ["GEMMARILLA_ENCODER"]
    runner = os.environ.get("GEMMARILLA_RUNNER", "zig/zig-out/bin/antfly-gemmarilla")
    fixture = Path(__file__).resolve().parents[2] / "web/memory/verification.json"
    data = json.loads(fixture.read_text())

    def run(head, row, *, check=True):
        return subprocess.run(
            [
                runner,
                "--extract-verified",
                encoder,
                head,
                row["question"],
                *row["documents"],
            ],
            check=check,
            capture_output=True,
            text=True,
            timeout=180,
        )

    for index, profile in [
        (5, "strict"),
        (0, "strict"),
        (4, "strict"),
        (2, "entity"),
        (3, "entity"),
    ]:
        row = data["cases"][index]
        expected = row["profiles"][profile]
        result = json.loads(run(results / profile, row).stdout)
        assert result["answer"] == (expected["answer"] or "UNKNOWN")
        evidence = result["evidence"]
        assert evidence["verification"]["decision"] == expected["reason"]
        assert evidence["verification"]["threshold"] == data["thresholds"][profile]
        assert evidence["open"] == (expected["answer"] is not None)
        if evidence["open"]:
            assert evidence["span_text"] == result["answer"]
            assert result["answer"] in row["documents"][evidence["document"]]
    # The head metadata and weights stay intact. Only the verifier binding differs.
    for name in ("span.json", "span-head.safetensors"):
        (tmp_path / name).symlink_to((results / "strict" / name).resolve())
    verifier = json.loads((results / "strict/verifier.json").read_text())
    verifier["head_sha256"] = "0" * 64
    (tmp_path / "verifier.json").write_text(json.dumps(verifier))
    rejected = run(tmp_path, data["cases"][0], check=False)
    assert rejected.returncode != 0 and "InvalidSpanVerifier" in rejected.stderr
