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
from types import SimpleNamespace

import gemma_copy_depth as depth
import pytest


def trials(margins=(-1, 1, 2)):
    # The second group is sufficient for adaptive, while a complete search
    # should choose the singleton with its larger margin.
    passes = [{"document": 2 * i, "margin": margin} for i, margin in enumerate(margins)]
    rows = []
    for mode, n in zip(
        depth.MODES,
        (0, 1, 3, next((i + 1 for i, v in enumerate(margins) if v > 0), 3)),
        strict=True,
    ):
        ev = None
        if n:
            best = max(passes[:n], key=lambda p: p["margin"])
            ev = {
                **best,
                "window_ids": [best["document"] + 500],
                "threshold": 0 if mode == "adaptive" else -5,
                "open": best["margin"] > 0
                if mode == "adaptive"
                else best["margin"] >= -5,
                "window_text": "London" if best["document"] == 4 else "Berlin",
            }
        token = ev["window_ids"][0] if ev and ev["open"] else 42
        rows.append(
            {
                "mode": mode,
                "evidence": ev,
                "passes": passes[:n],
                "inspected": min(n * 2, 5),
                "tokens": [token, 106],
                "answer": "London" if token == 504 else "Berlin",
                "first_ms": 50,
                "ms": 110,
            }
        )
    return rows


@pytest.mark.parametrize(
    "margins", [(0, 0, 0), (1, 1, 2), (-1, 1, 2), (-7, -6, -4), (-8, -8, -8)]
)
def test_adaptive_stops_at_first_positive_margin(margins):
    depth.check_modes(trials(margins))


def test_rejects_missed_early_exit_bad_rank_and_changed_answer():
    rows = trials()
    rows[-1] = dict(rows[2], mode="adaptive")
    with pytest.raises(ValueError, match="search trace"):
        depth.check_modes(rows)
    rows = trials()
    rows[2]["evidence"]["document"] = 5
    with pytest.raises(ValueError, match="selected passage"):
        depth.check_modes(rows)
    rows = trials((2, 1, 0))
    rows[-1]["evidence"]["window_ids"] = [123]
    with pytest.raises(ValueError, match="changed window"):
        depth.check_modes(rows)
    rows = trials((0, 0, 0))
    rows[-1]["tokens"] = [1]
    with pytest.raises(ValueError, match="equal prompts"):
        depth.check_modes(rows)
    with pytest.raises(ValueError, match="duplicate"):
        depth.check_modes(rows[:3] + [rows[0]])


def test_complete_pairs_and_reference_coverage(tmp_path):
    args = SimpleNamespace(
        sample=tmp_path / "sample", output=tmp_path / "runs", questions=1
    )
    source = {
        "name": "test",
        "source_hash": "abc",
        "documents": ["Berlin"] * 4 + ["London"] * 21,
        "answer": "London",
    }
    args.sample.write_text(
        json.dumps({"name": "warm", "source_hash": "warm"})
        + "\n"
        + json.dumps(source)
        + "\n"
    )
    run = {
        "name": "test",
        "source_hash": "abc",
        "order": list(range(25)),
        "trials": trials(),
    }
    args.output.write_text(json.dumps(run) + "\n")
    report = depth.score(args)
    assert report["reference_in_top_k"] == {2: 0, 5: 1, 25: 1}
    assert report["modes"]["top5"]["window_hits"] == 1
    assert report["modes"]["top5"]["source_hits"] == 1
    assert report["paired"]["top5-copy"]["changed_answers"] == 1
    assert report["paired"]["top5-copy"]["em"]["wins"] == 1
    run["order"][-1] = 1
    args.output.write_text(json.dumps(run) + "\n")
    with pytest.raises(ValueError, match="ranking"):
        depth.score(args)
    args.output.write_text("")
    with pytest.raises(ValueError, match="incomplete"):
        depth.score(args)
