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

import gemma_paper_eval as paper
import numpy as np
import pytest


def test_rank_stable_and_never_reads_a_third_block():
    class Store:
        def documents(self, i):
            return np.array([[0, 1], [1, 0], [1, 0]], np.float16)

        def question(self, i):
            return np.array([1, 0], np.float16)

    assert paper.best_two(Store(), 0) == [1, 2]


def test_unsupported_span_inputs_are_explicit():
    class Tokens:
        def encode(self, s):
            return [100 if s == "control" else 108] * len(s)

        def bos_id(self):
            return 2

    tok = Tokens()
    assert paper.layout(tok, "q", ["a" * 513])[1] == "document_length"
    assert paper.layout(tok, "q", ["control"])[1] == "control_token"
    assert paper.layout(tok, "q" * 256, ["doc"])[1] == "question_length"
    pair, reason = paper.layout(tok, "q", ["a" * 512, "b"])
    assert reason is None
    assert [len(d) for d in pair[1]] == [512, 1]


def test_no_missing_duplicate_or_swapped_rows(tmp_path):
    cases = [{"row": 0, "name": "a"}, {"row": 1, "name": "b"}]
    paper.save_batch(tmp_path / "z.jsonl", cases[:1])
    with pytest.raises(ValueError, match="incomplete"):
        paper.gather(tmp_path, cases)
    paper.save_batch(tmp_path / "x.jsonl", cases[1:])
    assert paper.gather(tmp_path, cases) == cases
    paper.save_batch(tmp_path / "z.jsonl", cases[1:])
    with pytest.raises(ValueError, match="invalid"):
        paper.gather(tmp_path, cases)


def test_paired_direction_and_repeated_collections():
    cases = [{"name": name, "collection_id": k // 2} for k, name in enumerate("abcd")]
    scores = {
        "qwen": dict.fromkeys("abcd", 0.5),
        "pooled": dict.fromkeys("abcd", 0.0),
        "copy": dict.fromkeys("abcd", 1.0),
    }
    report = paper.compare(cases, scores)
    change = report["copy_minus"]["qwen"]
    assert change["mean_delta"] == 50 and change["wins"] == 4
    assert change["cluster"] == {"collections": 2, "ci95": [50.0, 50.0]}
    del scores["pooled"]["c"]
    with pytest.raises(ValueError, match="unmatched"):
        paper.compare(cases, scores)


def test_closed_gate_and_stop_validation():
    good = {
        "token_ids": [12, 106],
        "generated_tokens": 2,
        "finish_reason": "eos",
        "prompt_tokens": 90,
    }
    record = {"name": "x", "reason": "gate", "open": False}
    row = {"name": "x", "reason": "gate", "pooled": good, "copy": good.copy()}

    def verify():
        paper.verify_outputs(
            [{"name": "x"}],
            [row],
            [record],
            {"paper_max_new_tokens": 8, "max_length": 128},
        )

    verify()
    row["copy"]["token_ids"] = [13, 106]
    with pytest.raises(ValueError, match="closed gate"):
        verify()
    good["token_ids"] = [13, 106]
    record.update(open=True, document=0, ranking=[0, 1], window_ids=[12])
    row["copy"]["token_ids"] = [106, 106]
    with pytest.raises(ValueError, match="invalid generation"):
        verify()


def test_paper_comparison_needs_no_qwen_generations():
    cases = [{"name": "case", "collection_id": 0}]
    result = paper.compare(cases, {"copy": {"case": 1}, "pooled": {"case": 0}})
    assert result["copy_minus"]["pooled"]["mean_delta"] == 100
    assert set(result["scores"]) == {"pooled", "copy"}


def test_partial_summary_checks_head_and_omits_macro(tmp_path):
    import json

    def add(task, head):
        d = tmp_path / task
        d.mkdir(exist_ok=True)
        count = paper.ev.EXPECTED_TEST_ROWS[task]
        paper.write(
            d / "run.json",
            {
                "target": task,
                "split": "test",
                "size": count,
                "head": head,
                "threshold": -1,
            },
        )
        paper.write(
            d / "report.json",
            {
                "target": task,
                "metric": paper.ev.PRIMARY_METRIC[task],
                "test": count,
                "paper": paper.PUBLISHED[task],
                "budget": 8,
                "evidence": {"gate": count},
                "full": {
                    "scores": {"copy": 51, "pooled": 51},
                    "copy_minus": {
                        "pooled": {
                            "rows": count,
                            "cluster": None,
                            "ci_low": 0,
                            "ci_high": 0,
                            "mean_delta": 0,
                            "wins": 0,
                            "losses": 0,
                        }
                    },
                },
            },
        )

    add("pubmedqa", "one")
    paper.summarize(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["rows"] == 100 and not summary["complete"] and "macro" not in summary
    assert (
        "| PubMedQA | Accuracy | 100 | 59.00 | 51.00 | 51.00 | -8.00 |"
        in (tmp_path / "REPORT.md").read_text()
    )
    add("factkg", "two")
    with pytest.raises(ValueError, match="single head"):
        paper.summarize(tmp_path)
