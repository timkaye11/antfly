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

"""Stage 3, personalization, evaluation arms, scoring, epoch selection and
the Zig handoff on the CPU with tiny random-weight models (the scorer for
choice benchmarks is a deterministic fake embedder; the real one is
Qwen3-Embedding-4B on the GPU)."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import gemma_soft_eval as ev
import gemma_soft_memory as gsm
import gemma_vector_store as vs
import numpy as np
import pytest
import qwen_hybrid_eval as q
import torch


def fake_embed(texts):
    rows = []
    for text in texts:
        digest = hashlib.sha256(text.strip().lower().encode()).digest()
        vector = (
            np.frombuffer(digest * 4, dtype=np.uint8)[:64].astype(np.float32) - 127.5
        )
        rows.append(vector / np.linalg.norm(vector))
    return np.stack(rows)


def eval_args(assets, benchmarks, *argv):
    return ev.build_parser().parse_args(
        [
            argv[0],
            "--data-root",
            str(benchmarks["data"]),
            "--decoder",
            str(assets["decoder"]),
            "--upstream-source",
            str(assets["upstream"]),
            *argv[1:],
        ]
    )


@pytest.fixture(scope="module")
def evaluator(tiny_assets, tiny_benchmarks, tmp_path_factory):
    args = eval_args(
        tiny_assets,
        tiny_benchmarks,
        "generate",
        "--device",
        "cpu",
        "--vector-store",
        str(tiny_benchmarks["store"]),
        "--output",
        str(tmp_path_factory.mktemp("evaluator")),
    )
    torch.manual_seed(0)
    built = ev.Evaluator(args, "cpu")
    yield built
    built.close()


def rows_of(benchmarks, config, split, count):
    split_rows = gsm.ParquetSplit(
        benchmarks["data"], config, split, optional=("collection_id", "choices", "hard")
    )
    return [split_rows.row(i) for i in range(count)]


def test_batched_greedy_generation_matches_one_row_at_a_time(
    evaluator, tiny_benchmarks
):
    protocol = ev.target_protocol("triviaqa", evaluator.args.upstream_source, 5)
    rows = rows_of(tiny_benchmarks, "triviaqa", "test", 3)
    prompts = [evaluator.memory_prompt(protocol, r["question"])[0] for r in rows]
    prompts[1] = prompts[1] + evaluator.tokenizer.encode(
        " extra words here", add_special_tokens=False
    )
    memories, _ = evaluator.memory_rows(rows)
    batched = ev.greedy_batch(evaluator.trainer, prompts, 5, memories)
    for index, prompt in enumerate(prompts):
        alone = ev.greedy_batch(
            evaluator.trainer, [prompt], 5, memories[index : index + 1]
        )
        assert alone[0] == batched[index]
    # The single-row path agrees with the trainer's own generate_with_memory.
    reference = gsm.generate_with_memory(
        evaluator.trainer.models["decoder"],
        evaluator.trainer.text,
        torch.tensor([prompts[0]]),
        torch.tensor([prompts[0]]) == gsm.PLACEHOLDER_ID,
        memories[:1],
        evaluator.trainer.pad_id,
        evaluator.trainer.eos_ids,
        5,
    )
    assert batched[0][0] == reference
    text_prompts = [
        evaluator.baseline_prompt(protocol, r["question"], [])[0] for r in rows
    ]
    text = ev.greedy_batch(evaluator.trainer, text_prompts, 4)
    for index, prompt in enumerate(text_prompts):
        assert ev.greedy_batch(evaluator.trainer, [prompt], 4)[0] == text[index]


def test_prompts_follow_upstream_evaluate_and_evaluate_baselines(
    evaluator, tiny_benchmarks, monkeypatch
):
    tokenizer = evaluator.tokenizer
    trivia = ev.target_protocol("triviaqa", evaluator.args.upstream_source)
    benchmarks = ev.pinned_benchmarks(evaluator.args.upstream_source)
    assert trivia["system"] == benchmarks.TRIVIA_PROMPT
    assert (
        trivia["suffix"] == benchmarks.TRIVIA_SUFFIX and trivia["max_new_tokens"] == 64
    )
    ids, length = evaluator.memory_prompt(trivia, "  Who wrote it?  ")
    text = tokenizer.decode(ids)
    assert ids.count(gsm.PLACEHOLDER_ID) == 16 and length == len(ids)
    assert (
        benchmarks.TRIVIA_PROMPT in text
        and "Who wrote it?" + benchmarks.TRIVIA_SUFFIX in text
    )
    short = dict(trivia, max_length=40)
    cut, full = evaluator.memory_prompt(short, "Who wrote it?")
    assert len(cut) == 40 and full > 40 and cut == ids[:40]  # right truncation
    # Baselines: the BaselineProtocol prompt, chunks first, front truncation.
    narrative = ev.target_protocol("narrativeqa", evaluator.args.upstream_source)
    ids, length, budget = evaluator.baseline_prompt(
        narrative, "Who is it?", ["First chunk.", "Second chunk."]
    )
    text = tokenizer.decode(ids)
    assert narrative["baseline"]["system"] in text and budget == 64
    assert (
        text.index("First chunk.")
        < text.index("Second chunk.")
        < text.index("Who is it?")
    )
    monkeypatch.setattr(q, "RETRIEVAL_CONTEXT_LENGTH", 64 + q.GENERATION_RESERVE + 20)
    cut, full, _ = evaluator.baseline_prompt(narrative, "Who is it?", ["word " * 50])
    assert len(cut) == 20 and full > 20 and tokenizer.decode(cut).endswith("model\n")


def test_rag_arm_retrieves_by_pooled_cosine_and_noise_replaces_documents(
    evaluator, tiny_benchmarks
):
    protocol = ev.target_protocol("triviaqa", evaluator.args.upstream_source, 2)
    rows = rows_of(tiny_benchmarks, "triviaqa", "test", 2)
    records, _ = evaluator.run_batch(protocol, "rag-5", rows)
    split = evaluator.store.split("triviaqa", "test")
    for row, record in zip(rows, records):
        docs = torch.from_numpy(split.documents(row["row"]).astype(np.float32))
        question = torch.from_numpy(split.question(row["row"]).astype(np.float32))
        scores = torch.nn.functional.cosine_similarity(docs, question[None], dim=-1)
        assert record["rag_chunks"] == scores.argsort(descending=True)[:5].tolist()
        text = evaluator.tokenizer.decode(record["prompt_ids"])
        assert all(row["documents"][i] in text for i in record["rag_chunks"])
    plain, keys = evaluator.memory_rows(rows)
    noisy, noisy_keys = evaluator.memory_rows(rows, noise=True)
    assert keys == noisy_keys and not torch.allclose(plain, noisy)
    again, _ = evaluator.memory_rows(rows, noise=True)
    assert torch.equal(noisy, again)  # per-row seeded noise


def test_rank_zero_owns_generation_metadata_and_resume_checks_identity(
    tiny_assets, tiny_benchmarks, tmp_path, monkeypatch
):
    args = eval_args(
        tiny_assets,
        tiny_benchmarks,
        "generate",
        "--device",
        "cpu",
        "--vector-store",
        str(tiny_benchmarks["store"]),
        "--benchmarks",
        "triviaqa",
        "--arms",
        "closed-book",
        "--output",
        str(tmp_path),
    )
    split, indices = ev.eval_rows(args, "triviaqa", "test")
    protocol = ev.target_protocol("triviaqa", args.upstream_source)
    writes = []
    save = ev.save_json

    def track(path, value):
        writes.append(path)
        save(path, value)

    monkeypatch.setattr(ev, "save_json", track)

    def prepare(rank):
        return ev.generation_metadata(args, "triviaqa", split, indices, protocol, rank)

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(prepare, reversed(range(8))))
    assert writes == [tmp_path / "triviaqa" / "generation.json"]
    assert all(r == results[0] for r in results)
    assert prepare(0) == results[0] and len(writes) == 1
    args.max_new_tokens = 1
    with pytest.raises(ValueError, match="fresh output"):
        prepare(1)
    args.first, args.require_full = 1, True
    with pytest.raises(ValueError, match="require-full"):
        ev.eval_rows(args, "triviaqa", "test")
    # Other ranks may still be appending when a resumed worker starts.
    peer = ev.shard_path(tmp_path, 1, 2)
    peer.write_text('{"name":')
    row = '{"name":"triviaqa:test:0","row":0}\n'
    ev.shard_path(tmp_path, 0, 2).write_text(row)
    assert len(ev.read_rows(tmp_path, rank=0, world=2)) == 1
    peer.write_text(row)
    with pytest.raises(ValueError, match="duplicate"):
        ev.read_rows(tmp_path)


def test_soundness_verdict_and_eval_projection(tmp_path):
    def report(target, low, high):
        n = ev.EXPECTED_TEST_ROWS[target]
        return {
            "split": "test",
            "split_rows": n,
            "rows_selected": n,
            "arms": {a: {"rows": n, "complete": True} for a in ev.ARMS},
            "intervals": {
                "soft-minus-rag-5": {"rows": n},
                "soft-minus-closed-book": {
                    "rows": n,
                    "ci_low": low,
                    "ci_high": high,
                    "mean_delta": (low + high) / 2,
                },
            },
        }

    good = {t: report(t, 0.5, 3.0) for t in gsm.STAGE3_CONFIGS}
    assert ev.soundness(good)["verdict"] == "sound"
    for field in (
        {"rows_selected": 1},
        {"split": "validation"},
        {"budget_override": 3},
    ):
        incomplete = dict(good, triviaqa={**good["triviaqa"], **field})
        assert ev.soundness(incomplete)["verdict"] == "incomplete"
    incomplete = dict(good, triviaqa=report("triviaqa", 1, 1))
    incomplete["triviaqa"]["intervals"]["soft-minus-closed-book"]["rows"] = 1
    assert ev.soundness(incomplete)["verdict"] == "incomplete"
    weak = dict(good, triviaqa=report("triviaqa", -0.5, 2.0))
    assert ev.soundness(weak)["verdict"] == "not sound"
    harmful = dict(good, lamp7=report("lamp7", -4.0, -1.0))
    assert ev.soundness(harmful)["verdict"] == "not sound"
    fine = dict(good, lamp7=report("lamp7", -4.0, 0.5))  # not significantly below
    assert ev.soundness(fine)["verdict"] == "sound"
    partial = {t: good[t] for t in ("triviaqa", "factkg")}
    verdict = ev.soundness(partial)
    assert verdict["verdict"] == "incomplete" and "narrativeqa" in verdict["missing"]
    for target, arm, seconds in (
        ("triviaqa", "soft", 0.5),
        ("triviaqa", "rag-5", 1.0),
        ("enwiki", "soft", 0.5),
        ("pv4", "soft", 1.0),
        ("pmv2", "soft", 1.0),
    ):
        directory = tmp_path / target / arm
        directory.mkdir(parents=True)
        (directory / "rows.rank-00-of-01.jsonl").write_text(
            "".join(
                json.dumps({"name": f"n{i}", "row": i, "seconds": seconds}) + "\n"
                for i in range(4)
            )
        )
    projection = ev.eval_projection(tmp_path, (2, 8))
    jobs = {(j["kind"], j["target"], j["arm"]): j for j in projection["jobs"]}
    assert jobs[("test", "triviaqa", "soft")]["gpu_hours"] == round(500 * 0.5 / 3600, 2)
    assert jobs[("selection", "triviaqa", "soft")]["rows"] == 5 * 17_444
    assert jobs[("personalization", "pv4", "soft")]["rows"] == 5 * 1755
    assert jobs[("personalization", "pmv2", "soft")]["rows"] == 5 * 2059
    assert jobs[("restatement", "enwiki", "soft")]["rows"] == 3 * 512
    assert projection["generations"] == 318_152
    assert "narrativeqa/soft" in projection["unmeasured"]


def test_strict_score_requires_all_auxiliary_jobs(tmp_path, monkeypatch):
    args = ev.build_parser().parse_args(
        ["score", "--output", str(tmp_path), "--require-full"]
    )
    args.benchmarks = ",".join(ev.TARGETS)
    reports = {}
    for t, n in ev.EXPECTED_TEST_ROWS.items():
        reports[t] = {
            "primary_metric": "accuracy",
            "split": "test",
            "rows_selected": n,
            "split_rows": n,
            "arms": {
                a: {"rows": n, "complete": True, "metrics": {"accuracy": 100}}
                for a in ev.ARMS
            },
            "intervals": {
                "soft-minus-closed-book": {
                    "rows": n,
                    "ci_low": 1,
                    "ci_high": 2,
                    "mean_delta": 1.5,
                },
                "soft-minus-rag-5": {
                    "rows": n,
                    "ci_low": 1,
                    "ci_high": 2,
                    "mean_delta": 1.5,
                },
            },
        }
    reports["enwiki"] = {
        "primary_metric": "rougeL",
        "split": "validation",
        "rows_selected": 512,
        "split_rows": 10017,
        "indices_sha256": ev.fingerprint(q.sample_rows(10017, 512, 23)),
        "budget_override": None,
        "max_new_tokens": 512,
        "arms": {"soft": {"rows": 512, "complete": True, "metrics": {"rougeL": 50}}},
        "intervals": {},
    }
    monkeypatch.setattr(ev, "score_target", lambda args, t, *_: reports[t])
    with pytest.raises(ValueError, match="factkg/soft-noise"):
        ev.score(args)
    assert (
        json.loads((tmp_path / "result.json").read_text())["soundness"]["verdict"]
        == "incomplete"
    )
    reports["factkg"]["intervals"]["noise-minus-soft"] = {
        "rows": 9041,
        "ci_low": -2,
        "ci_high": -1,
        "mean_delta": -1.5,
    }
    assert ev.score(args)["soundness"]["verdict"] == "sound"
    reports["enwiki"]["indices_sha256"] = "wrong sample"
    with pytest.raises(ValueError, match="enwiki/soft"):
        ev.score(args)


def test_expected_test_rows_match_the_local_data():
    root = gsm.DEFAULT_ASSETS["data_root"]
    if not (root / "data").exists():
        pytest.skip("Memorilla-Data is not on this machine")
    import pyarrow.parquet as pq

    for target, expected in ev.EXPECTED_TEST_ROWS.items():
        files = gsm.split_files(root, target, "test")
        assert sum(pq.ParquetFile(f).metadata.num_rows for f in files) == expected
    for target, expected in ev.VALIDATION_ROWS.items():
        files = gsm.split_files(root, target, "validation")
        assert sum(pq.ParquetFile(f).metadata.num_rows for f in files) == expected


def train(argv):
    gsm.main(["train", "--device", "cpu", *argv])


def test_stage3_personalization_evaluation_selection_and_handoff(
    tiny_assets, tiny_benchmarks, tmp_path
):
    data, store = tiny_benchmarks["data"], tiny_benchmarks["store"]
    common = [
        "--data-root",
        str(data),
        "--decoder",
        str(tiny_assets["decoder"]),
        "--upstream-source",
        str(tiny_assets["upstream"]),
        "--vector-store",
        str(store),
        "--batch",
        "2",
        "--skip-initial-eval",
    ]
    stage1, stage3, pv4 = tmp_path / "stage1", tmp_path / "stage3", tmp_path / "pv4"
    train(
        [
            "--recipe",
            "stage1",
            "--reader-streams",
            "pooled",
            "--effective-batch",
            "4",
            "--max-steps",
            "1",
            "--max-answer-tokens",
            "16",
            "--output",
            str(stage1),
            *common,
        ]
    )
    train(
        [
            "--recipe",
            "stage3",
            "--init",
            str(stage1),
            "--effective-batch",
            "16",
            "--epochs",
            "2",
            "--save-every",
            "4",
            "--output",
            str(stage3),
            *common,
        ]
    )
    protocol = json.loads((stage3 / "protocol.json").read_text())
    assert (protocol["epochs"], protocol["effective_batch"], protocol["lr"]) == (
        2,
        16,
        1e-4,
    )
    assert protocol["max_tokens"] == protocol["max_answer_tokens"] == 2048
    assert protocol["warmup_steps"] == int(0.1 * protocol["steps"])
    assert protocol["upstream_recipe"]["file"] == "configs/stage3_multitask.yaml"
    assert protocol["upstream_recipe"]["values"]["datasets"] == list(gsm.STAGE3_CONFIGS)
    assert protocol["deviations"] == list(gsm.STAGE3_DEVIATIONS)
    assert (
        protocol["validation_rows"] == "all" and protocol["eval_every_epochs"] == 0.25
    )
    assert [m["config"] for m in protocol["mixture"]] == [*gsm.STAGE3_CONFIGS, "enwiki"]
    assert protocol["reader_streams"] == "pooled" and protocol["reader_dropout"] == 0.1
    result = json.loads((stage3 / "result.json").read_text())
    epochs = [e["epoch"] for e in result["epoch_checkpoints"]]
    assert epochs == [0, 1] and all(
        (stage3 / f"epoch-{e:02d}" / "candidate.json").exists() for e in epochs
    )
    size = protocol["epoch_examples"]
    quarters = [e["epoch"] for e in result["evaluations"]]
    assert len(quarters) == 8 and quarters[3] == 1.0 and quarters[-1] == 2.0
    assert set(result["evaluations"][0]["validation"]) == {
        "pv4",
        "pmv2",
        "factkg",
        "triviaqa",
        "narrativeqa",
        "enwiki",
    }
    assert result["evaluations"][0]["validation"]["pv4"]["examples"] == 4  # every row
    ends = [e["step"] for e in result["epoch_checkpoints"]]
    kept = sorted(
        int(p.stem.split("-")[1]) for p in (stage3 / "checkpoints").glob("step-*.pt")
    )
    saved = sorted({4 * k for k in range(1, ends[-1] // 4 + 1)} | set(ends))
    assert (
        kept == sorted(set(saved[-3:]) | set(ends))
        and result["retained_checkpoints"] == kept
    )
    assert (stage3 / "resume.pt").stat().st_ino == (
        stage3 / "checkpoints" / f"step-{ends[-1]:07d}.pt"
    ).stat().st_ino
    assert result["cursor"] == 2 * size
    assert (
        sum(step["enwiki_examples"] for step in result["history"])
        == 2 * protocol["mixture"][-1]["examples"]
    )
    train(
        [
            "--recipe",
            "personalization-pv4",
            "--init",
            str(stage3 / "epoch-01"),
            "--epochs",
            "2",
            "--output",
            str(pv4),
            *common,
        ]
    )
    personal = json.loads((pv4 / "protocol.json").read_text())
    assert (
        personal["effective_batch"] == 16
        and personal["upstream_recipe"]["file"] == "configs/personalization_pv4.yaml"
    )
    assert [m["config"] for m in personal["mixture"]] == ["pv4"]
    # Validation generation for every epoch, scoring and selection.
    validation = tmp_path / "validation"
    runs = {
        "stage3": (stage3, "pv4,pmv2,factkg,triviaqa,narrativeqa"),
        "pv4": (pv4, "pv4"),
    }
    for key, (run, targets) in runs.items():
        for directory in ev.epoch_dirs(run):
            output = validation / key / directory.name
            ev.generate(
                eval_args(
                    tiny_assets,
                    tiny_benchmarks,
                    "generate",
                    "--device",
                    "cpu",
                    "--vector-store",
                    str(store),
                    "--benchmarks",
                    targets,
                    "--arms",
                    "soft",
                    "--split",
                    "validation",
                    "--candidate",
                    str(directory),
                    "--max-new-tokens",
                    "3",
                    "--batch",
                    "4",
                    "--output",
                    str(output),
                )
            )
            ev.score(
                eval_args(
                    tiny_assets,
                    tiny_benchmarks,
                    "score",
                    "--output",
                    str(output),
                    "--resamples",
                    "100",
                ),
                scorer=ev.ChoiceScorer(embed=fake_embed),
            )
    selection_path = tmp_path / "selection.json"
    select_args = ev.build_parser().parse_args(
        [
            "select-epochs",
            "--data-root",
            str(data),
            "--run",
            f"stage3={stage3}",
            "--run",
            f"pv4={pv4}",
            "--validation-root",
            str(validation),
            "--output",
            str(selection_path),
        ]
    )
    report_path = validation / "pv4" / "epoch-00" / "pv4" / "result.json"
    original = report_path.read_text()
    partial = json.loads(original)
    partial["arms"]["soft"]["complete"] = False
    report_path.write_text(json.dumps(partial))
    with pytest.raises(ValueError, match="mismatched validation"):
        ev.select_epochs(select_args)
    report_path.write_text(original)
    selection = ev.select_epochs(select_args)
    chosen = selection["benchmarks"]
    for target in ("pubmedqa", "lamp4", "lamp7"):
        assert chosen[target]["rule"] == gsm.NO_VALIDATION_SELECTION
        assert (
            chosen[target]["epoch"] == "epoch-01"
            and chosen[target]["validation_scores"] is None
        )
    assert chosen["pv4"]["run"] == "pv4" and chosen["pmv2"]["run"] == "stage3"
    for target in ("pv4", "triviaqa"):
        scores = chosen[target]["validation_scores"]
        assert chosen[target]["epoch"] == next(
            k for k in sorted(scores) if scores[k] == max(scores.values())
        )
    # Test arms (two ranks are covered by the shard layout), noise, restatement.
    test = tmp_path / "test"
    base = [
        "--device",
        "cpu",
        "--vector-store",
        str(store),
        "--selection",
        str(selection_path),
        "--max-new-tokens",
        "3",
        "--batch",
        "4",
        "--output",
        str(test),
    ]
    ev.generate(eval_args(tiny_assets, tiny_benchmarks, "generate", *base))
    ev.generate(
        eval_args(
            tiny_assets,
            tiny_benchmarks,
            "generate",
            *base,
            "--benchmarks",
            "factkg",
            "--arms",
            "soft-noise",
        )
    )
    ev.generate(
        eval_args(
            tiny_assets,
            tiny_benchmarks,
            "generate",
            *base,
            "--benchmarks",
            "enwiki",
            "--arms",
            "soft",
            "--limit",
            "3",
        )
    )
    soft_rows = ev.read_rows(test / "pv4" / "soft")
    assert {r["reader"] for r in soft_rows} == {chosen["pv4"]["reader"]}
    assert all(r["prompt_ids"].count(gsm.PLACEHOLDER_ID) == 16 for r in soft_rows)
    summary = ev.score(
        eval_args(
            tiny_assets,
            tiny_benchmarks,
            "score",
            "--output",
            str(test),
            "--resamples",
            "200",
            "--report-doc-tokens",
        ),
        scorer=ev.ChoiceScorer(embed=fake_embed),
    )
    assert summary["soundness"]["verdict"] == "incomplete"
    assert set(summary["soundness"]["missing"]) == set(gsm.STAGE3_CONFIGS)
    assert summary["noise_test"]["noise_minus_soft"]["rows"] == 4
    assert summary["restatement"]["rows"] == 3
    factkg = json.loads((test / "factkg" / "result.json").read_text())
    assert set(factkg["arms"]) == {"closed-book", "rag-5", "soft", "soft-noise"}
    assert factkg["intervals"]["soft-minus-closed-book"]["resamples"] == 200
    narrative = json.loads((test / "narrativeqa" / "result.json").read_text())
    assert narrative["arms"]["soft"]["by_question_type"]
    assert narrative["document_tokens"]["soft_memory_rows"] == 16
    assert (test / "result.md").read_text().startswith("# Gemmarilla evaluation")
    per_row = (test / "pv4" / "soft" / "per_row.jsonl").read_text().splitlines()
    assert len(per_row) == 4
    pv4_result = json.loads((test / "pv4" / "result.json").read_text())
    assert "accuracy_hard" in pv4_result["arms"]["soft"]["metrics"]
    # Handoff: readers, protocol, prompts and Zig reference rows.
    handoff = tmp_path / "handoff"
    ev.export(
        eval_args(
            tiny_assets,
            tiny_benchmarks,
            "export",
            "--device",
            "cpu",
            "--vector-store",
            str(store),
            "--stage3",
            str(stage3),
            "--selection",
            str(selection_path),
            "--cases",
            "2",
            "--max-new-tokens",
            "3",
            "--output",
            str(handoff),
        )
    )
    candidate = json.loads((handoff / "candidate.json").read_text())
    for name, sha in candidate["files"].items():
        assert vs.sha256_file(handoff / name) == sha
    bundle = json.loads((handoff / "protocol.json").read_text())
    assert bundle["recipes"]["pooled_row_rule"] == vs.RECIPE
    assert bundle["checkpoint_choice"]["pv4"]["handoff_reader"].startswith(
        "readers/pv4-"
    )
    assert (
        handoff
        / bundle["checkpoint_choice"]["lamp7"]["handoff_reader"]
        / "reader.safetensors"
    ).exists()
    store_split = vs.VectorStore(store).split("triviaqa", "test")
    cases = json.loads((handoff / "reference" / "triviaqa" / "cases.json").read_text())
    assert [c["row"] for c in cases["cases"]] == [0, 1]
    vectors = np.fromfile(
        handoff / "reference/triviaqa/vectors.f32", dtype="<f4"
    ).reshape(-1, 768)
    questions = np.fromfile(
        handoff / "reference/triviaqa/questions.f32", dtype="<f4"
    ).reshape(-1, 768)
    memories = np.fromfile(
        handoff / "reference/triviaqa/memories.f32", dtype="<f4"
    ).reshape(-1, cases["memory_width"])
    assert memories.shape[0] == 2 * 16 and cases["memory_width"] == 64
    for index, case in enumerate(cases["cases"]):
        docs = vectors[case["offset"] : case["offset"] + case["documents"]]
        assert np.array_equal(
            docs, store_split.documents(case["row"]).astype(np.float32)
        )
        assert np.array_equal(
            questions[index], store_split.question(case["row"]).astype(np.float32)
        )
        assert (
            case["memory_offset"] == 16 * index
            and case["prompt_ids"].count(gsm.PLACEHOLDER_ID) == 16
        )
        assert case["generated_ids"] and case["answer"] is not None
    # The memory rows are the selected reader's output for the stored vectors.
    from safetensors.torch import load_file

    reader = gsm.build_reader(
        tiny_assets["upstream"], gsm.reader_config(16, 768, 64), 23
    )
    reader.load_state_dict(
        load_file(
            str(
                handoff
                / bundle["checkpoint_choice"]["triviaqa"]["handoff_reader"]
                / "reader.safetensors"
            )
        )
    )
    reader.eval()
    first = cases["cases"][0]
    keys = torch.from_numpy(
        vectors[first["offset"] : first["offset"] + first["documents"]]
    )[None]
    with torch.no_grad():
        rows = reader(
            keys,
            torch.zeros(1, keys.shape[1], dtype=torch.bool),
            torch.from_numpy(questions[:1]),
        )
    assert np.allclose(rows[0].numpy(), memories[:16], atol=1e-5)
    prompt = json.loads((handoff / "prompts" / "triviaqa.json").read_text())
    assert prompt["max_new_tokens"] == 64 and prompt["suffix"].endswith("Your answer:")
