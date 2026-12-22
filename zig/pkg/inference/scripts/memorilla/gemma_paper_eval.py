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

"""Evaluate a frozen top-two span head against pooled Gemmarilla and Table 11.

Generation needs only the Gemmarilla models. Optionally audit and pair saved
soft-arm predictions from a previous Qwen Memorilla run on the same rows.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import gemma_copy_study as study
import gemma_soft_eval as ev
import gemma_span_copy as span
import gemma_vector_store as vs
import numpy as np
import pyarrow.parquet as pq
import torch

# Stanford Memorilla v3, Table 11. Never used to select a checkpoint or policy.
PUBLISHED = {
    "pv4": 66.65,
    "pmv2": 44.60,
    "factkg": 84.33,
    "triviaqa": 57.00,
    "narrativeqa": 19.31,
    "pubmedqa": 59.00,
    "lamp4": 18.15,
    "lamp7": 48.37,
}
SECONDARY = {
    "pv4": {"accuracy_hard": 41.97},
    "triviaqa": {"bleu1": 58.66, "bleu4": 14.79, "f1": 60.60},
    "narrativeqa": {"bleu1": 16.36, "rouge1": 19.68, "f1": 16.56},
    "lamp4": {"rouge1": 20.30, "f1": 15.54, "meteor": 11.41},
    "lamp7": {"rouge1": 54.40, "f1": 44.96, "meteor": 40.37},
}


def supplementary(target, metrics, methods, scores):
    if target not in SECONDARY:
        return {}
    result = {"paper": SECONDARY[target]}
    for arm, rs in methods.items():
        if target == "pv4":
            hard = [scores[arm][r["name"]] for r in rs if r.get("hard")]
            if not hard:
                raise ValueError("no hard PV4 rows")
            result["hard_rows"] = len(hard)
            result[arm] = {"accuracy_hard": 100 * float(np.mean(hard))}
        else:
            names = tuple(SECONDARY[target])
            preds = [metrics.clean_generation(r["predictions"]["full"]) for r in rs]
            refs = [str(r["answer"]).strip() for r in rs]
            values = metrics.generation_metrics(preds, refs, names)
            result[arm] = {k: 100 * v for k, v in values.items()}
    return result


def rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".new")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def source(args, target):
    paths = sorted(
        (args.assets / "data/memorilla-data/data" / target).glob("test-*.parquet")
    )
    if not paths:
        raise FileNotFoundError(target)
    return paths


def references(args, target):
    paths = source(args, target)
    columns = [k for k in pq.read_schema(paths[0]).names if k != "documents"]
    cases = pq.read_table(paths, columns=columns).to_pylist()
    if len(cases) != ev.EXPECTED_TEST_ROWS[target]:
        raise ValueError(f"wrong split length {target}")
    for i, r in enumerate(cases):
        r.update(name=ev.q.case_name(target, "test", i, r["collection_id"]), row=i)
    return cases


def validate_prediction(target, case, r, protocol):
    if not (
        r["target"] == target
        and r["name"] == case["name"]
        and r["row"] == case["row"]
        and r["question"].strip() == case["question"].strip()
        and r["answer"].strip() == case["answer"].strip()
        and (r.get("choices") or []) == (case.get("choices") or [])
        and bool(r.get("hard")) == bool(case.get("hard"))
        and r["arm"] == "soft"
        and r["memory_rows"] == 16
        and not r.get("canonicalized")
        and not r.get("prompt_truncated_from")
        and r["system_prompt"] == protocol["system"]
        and r["max_new_tokens"] == protocol["paper_max_new_tokens"]
        and 0 < len(r["token_ids"]) == r["generated_tokens"] <= r["max_new_tokens"]
        and isinstance(r["predictions"]["full"], str)
    ):
        raise ValueError(f"Qwen prediction mismatch {case['name']}")


def audit(args, target, protocol, cases, directory):
    # The original full study set aside 300 TEST rows each on six tasks
    # for experiments on other heads. Include these untouched soft outputs too.
    base = args.archive / "qwen-span-copy"
    initial = args.archive / "qwen-hybrid/paper" / target
    sources = [base / "robust/soft" / target, base / "val" / target]
    if target in ("triviaqa", "pubmedqa"):
        sources = [initial]
    expected = target if target in ("pv4", "pmv2") else "stage3"
    checkpoint = args.assets / "checkpoints" / expected / "memory.pt"
    sha = span.digest(checkpoint)
    outputs = {}
    provenance = []
    for root in [initial, *[p for p in sources if p != initial]]:
        (receipt,) = [
            p
            for p in root.glob("run-*.json")
            if "soft" in json.loads(p.read_text())["arm_runs"]
        ]
        config = json.loads(receipt.read_text())
        if not (
            config["completed"]
            and config["target"] == target
            and "soft" in config["arms"]
            and Path(config["released_checkpoint"]).name == expected
            and config.get("released_checkpoint_memory_sha256", sha) == sha
            and all(
                config["protocol"][k] == protocol[k]
                for k in ("system", "suffix", "max_new_tokens", "scoring")
            )
        ):
            raise ValueError(f"incompatible Qwen run {receipt}")
        path = root / "soft.jsonl"
        seen = set()
        for r in rows(path):
            i = r["row"]
            if i in seen or not 0 <= i < len(cases):
                raise ValueError(f"invalid row {i} in {path}")
            seen.add(i)
            validate_prediction(target, cases[i], r, protocol)
            if i in outputs and (
                root == sources[-1] or outputs[i]["token_ids"] != r["token_ids"]
            ):
                raise ValueError(f"overlapping or inconsistent predictions {path} {i}")
            outputs[i] = r
        if len(seen) != config["arm_runs"]["soft"]["rows_total"]:
            raise ValueError(f"incomplete run {path}")
        provenance.append(
            {
                "path": str(path),
                "sha256": span.digest(path),
                "rows": len(seen),
                "receipt_sha256": span.digest(receipt),
                "checkpoint_hash_recorded": "released_checkpoint_memory_sha256"
                in config,
            }
        )
    if set(outputs) != set(range(len(cases))):
        raise ValueError("incomplete test coverage")
    write(
        directory / "qwen.json",
        {
            "target": target,
            "checkpoint": expected,
            "sha256": sha,
            "inputs": provenance,
            "rows": len(cases),
            "protocol": protocol,
            "parquet": {p.name: span.digest(p) for p in source(args, target)},
        },
    )
    with (directory / "qwen.jsonl").open("w") as out:
        for i in range(len(cases)):
            print(json.dumps(outputs[i]), file=out)
    print("verified", target, len(cases), flush=True)


def layout(tok, question, docs):
    """Keep every question. Unsupported span inputs use the pooled prompt."""
    ids = [tok.encode(d) for d in docs]
    if not 1 <= len(ids) <= 2 or any(not d or len(d) > span.MAX_DOC for d in ids):
        return None, "document_length"
    if any(
        i < 107 or i in (255999, 256000) or 258880 <= i <= 258884
        for d in ids
        for i in d
    ):
        return None, "control_token"
    if len(tok.encode(f"Question: {question.strip()}\nPassage:\n")) > span.MAX_QUESTION:
        return None, "question_length"
    return (span.prefix(tok, question), ids), None


def evidence_batch(models, tok, cases, hits):
    encoder, head, threshold = models
    layouts = []
    ix = []
    records = [None] * len(cases)
    for i, (row, (order, docs)) in enumerate(zip(cases, hits, strict=True)):
        pair, reason = layout(tok, row["question"], docs)
        if reason:
            records[i] = {"open": False, "reason": reason, "ranking": order}
        else:
            layouts.append(pair)
            ix.append(i)
    if layouts:
        counts = [list(map(len, ds)) for _, ds in layouts]
        bounds = [span.span.doc_bounds(c) for c in counts]
        features = span.features(encoder, tok, layouts, 32, dual=True).split(
            [sum(c) for c in counts]
        )
        for batch in vs.length_batches([len(f) for f in features], 16384, 64):
            padded = span.span.pad_batch(
                [features[j] for j in batch], [bounds[j] for j in batch]
            )
            starts, ends, _ = head(*(t.cuda() for t in padded))
            starts, ends = starts.cpu(), ends.cpu()
            for slot, j in enumerate(batch):
                i = ix[j]
                order, docs = hits[i]
                n = len(features[j]) + 1
                try:
                    record = span.evidence(
                        tok,
                        docs,
                        list(range(len(docs))),
                        layouts[j][1],
                        starts[slot, :n],
                        ends[slot, :n],
                        threshold,
                    )
                except ValueError as exc:
                    if str(exc) != "nonliteral span":
                        raise
                    records[i] = {
                        "open": False,
                        "reason": "nonliteral",
                        "ranking": order,
                    }
                    continue
                record.update(
                    document=order[record["document"]],
                    ranking=order,
                    reason="open" if record["open"] else "gate",
                )
                records[i] = record
    return records


def best_two(store, i):
    docs = torch.from_numpy(store.documents(i)).double()
    question = torch.from_numpy(store.question(i)).double()
    return (docs @ question).argsort(descending=True, stable=True)[:2].tolist()


def batches(args, target, store, cases):
    i = 0
    for path in source(args, target):
        file = pq.ParquetFile(path)
        for batch in file.iter_batches(
            128, columns=["documents", "collection_id", "question"]
        ):
            col = batch.column(0)
            hits = []
            for j in range(len(batch)):
                r = cases[i + j]
                if (
                    r["collection_id"] != store.collection_id(i + j)
                    or r["collection_id"] != batch.column(1)[j].as_py()
                    or r["question"] != batch.column(2)[j].as_py()
                    or len(col[j]) != len(store.documents(i + j))
                ):
                    raise ValueError("source/vector mismatch")
                order = best_two(store, i + j)
                hits.append((order, [col[j][k].as_py() for k in order]))
            yield i, hits
            i += len(hits)
    if i != len(cases):
        raise ValueError("incomplete test documents")


def save_batch(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as out:
        for record in records:
            print(json.dumps(record, allow_nan=False), file=out)
    tmp.replace(path)


def gather(path, cases):
    results = {}
    for f in sorted(path.glob("*.jsonl")):
        for r in rows(f):
            i = r["row"]
            if not 0 <= i < len(cases) or cases[i]["name"] != r["name"] or i in results:
                raise ValueError(f"invalid record in {f}")
            results[i] = r
    if len(results) != len(cases):
        raise ValueError(f"incomplete {path}")
    return [results[i] for i in range(len(cases))]


def propose(args, target, store, cases, directory, head, threshold):
    dest = directory / "evidence"
    dest.mkdir(exist_ok=True)
    models = None
    for i, hits in batches(args, target, store, cases):
        path = dest / f"{i:05}.jsonl"
        if path.exists():
            continue
        # A resumed decode with complete evidence needs no encoder in GPU memory.
        if models is None:
            models = (span.encoder(args.encoder), head.cuda(), threshold)
            tok = span.tokenizer(args.encoder)
        batch = cases[i : i + len(hits)]
        records = evidence_batch(models, tok, batch, hits)
        save_batch(
            path,
            [
                dict(name=r["name"], row=r["row"], **e)
                for r, e in zip(batch, records, strict=True)
            ],
        )
        print(
            "evidence",
            target,
            i + len(hits),
            Counter(e["reason"] for e in records),
            time.ctime(),
            flush=True,
        )
    return gather(dest, cases)


def encode_memory(reader, store, ix):
    docs = [torch.from_numpy(store.documents(i)) for i in ix]
    lengths = torch.tensor([len(x) for x in docs])
    padded = torch.nn.utils.rnn.pad_sequence(docs, batch_first=True)
    mask = torch.arange(padded.size(1))[None, :] >= lengths[:, None]
    q = torch.from_numpy(np.stack([store.question(i) for i in ix]))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return reader(padded.cuda().float(), q.cuda().float(), mask.cuda())


def decode(trainer, tok, protocol, prompts, memory):
    predictions = ev.greedy_batch(
        trainer, prompts, protocol["paper_max_new_tokens"], memory
    )
    results = []
    for prompt, (ids, finish) in zip(prompts, predictions, strict=True):
        variants = {"full": tok.decode(ids, skip_special_tokens=True).strip()}
        if protocol["target"] == "narrativeqa":
            variants["32"] = tok.decode(ids[:32], skip_special_tokens=True).strip()
        results.append(
            {
                "predictions": variants,
                "generated_tokens": len(ids),
                "finish_reason": finish,
                "token_ids": ids,
                "prompt_tokens": len(prompt),
            }
        )
    return results


def generate(
    target, store, cases, directory, decoder, reader, protocol, evidence, batch_size
):
    trainer, tok = decoder
    dest = directory / "predictions"
    dest.mkdir(exist_ok=True)
    lengths = [len(store.documents(i)) for i in range(len(cases))]
    for ix in vs.length_batches(lengths, 131072, batch_size):
        path = dest / f"{ix[0]:05}.jsonl"
        if path.exists():
            continue
        memory = encode_memory(reader, store, ix)
        prompts = [study.prompt_ids(tok, protocol, cases[i]["question"]) for i in ix]
        pooled = decode(trainer, tok, protocol, prompts, memory)
        opened = [j for j, i in enumerate(ix) if evidence[i]["open"]]
        copied = pooled.copy()
        if opened:
            extra = [
                study.prompt_ids(
                    tok, protocol, cases[ix[j]]["question"], evidence[ix[j]]
                )
                for j in opened
            ]
            answers = decode(trainer, tok, protocol, extra, memory[opened])
            for j, result in zip(opened, answers, strict=True):
                copied[j] = result
        save_batch(
            path,
            [
                {
                    "name": cases[i]["name"],
                    "row": i,
                    "pooled": pooled[j],
                    "copy": copied[j],
                    "reason": evidence[i]["reason"],
                }
                for j, i in enumerate(ix)
            ],
        )
        print(
            "generated",
            target,
            len(ix),
            len(opened),
            len(list(dest.glob("*.jsonl"))),
            time.ctime(),
            flush=True,
        )
    return gather(dest, cases)


@torch.inference_mode()
def run(args, targets):
    import gemmarilla

    torch.backends.cuda.matmul.allow_tf32 = False
    config = gemmarilla.CONFIG
    if not Path(gemmarilla.ROOT).samefile(args.bundle):
        raise ValueError("wrong bundle on PYTHONPATH")
    assets = [(args.encoder, "encoder", "tokenizer.model")]
    if not args.evidence_only:
        assets.append((args.decoder, "decoder", "tokenizer.json"))
    for path, kind, tokenizer in assets:
        if (
            span.digest(path / "model.safetensors") != config[kind]["weights_sha256"]
            or span.digest(path / tokenizer) != config[kind]["tokenizer_sha256"]
        ):
            raise ValueError(f"wrong {kind}")
    head, threshold = span.load_head(args.head, args.encoder)
    if head.config["width"] != 1024:
        raise ValueError("expected dual span head")
    decoder = None
    for target in targets:
        directory = args.output / target
        protocol = ev.target_protocol(target, args.assets / "upstream")
        cases = references(args, target)
        variant = config["task_readers"][target]
        vs.verify_targets(
            args.vectors,
            [(target, "test")],
            tokenizer_sha256=config["encoder"]["tokenizer_sha256"],
        )
        store = vs.VectorStore(args.vectors).split(target, "test")
        if (
            len(store) != len(cases)
            or store.manifest["encoder"]["weights_sha256"]["model.safetensors"]
            != config["encoder"]["weights_sha256"]
        ):
            raise ValueError("wrong vectors")
        run = {
            "target": target,
            "split": "test",
            "size": len(cases),
            "variant": variant,
            "reader": config["variants"][variant]["sha256"],
            "threshold": threshold,
            "head": span.digest(args.head / "span-head.safetensors"),
            "vectors": span.digest(store.directory / "manifest.json"),
            "protocol": protocol,
            "batch": args.batch,
            "parquet": {p.name: span.digest(p) for p in source(args, target)},
        }
        receipt = directory / "run.json"
        if receipt.exists() and json.loads(receipt.read_text()) != json.loads(
            json.dumps(run)
        ):
            raise ValueError("run parameters changed")
        write(receipt, run)
        print("begin", target, variant, len(cases), time.ctime(), flush=True)
        evidence = propose(args, target, store, cases, directory, head, threshold)
        torch.cuda.empty_cache()
        print(
            "evidence complete",
            target,
            Counter(r["reason"] for r in evidence),
            time.ctime(),
            flush=True,
        )
        if args.evidence_only:
            continue
        if decoder is None:
            decoder = study.model_and_tokenizer(args.decoder)
        reader = gemmarilla.load_reader(variant, "cuda")
        generate(
            target,
            store,
            cases,
            directory,
            decoder,
            reader,
            protocol,
            evidence,
            args.batch,
        )
        print("complete", target, time.ctime(), flush=True)


def verify_outputs(cases, predictions, evidence, protocol):
    for case, r, record in zip(cases, predictions, evidence, strict=True):
        if (
            r["name"] != case["name"]
            or record["name"] != case["name"]
            or r["reason"] != record["reason"]
        ):
            raise ValueError("case mismatch")
        if not record["open"] and r["pooled"] != r["copy"]:
            raise ValueError("closed gate changed generation")
        if record["open"] and (
            record["document"] not in record["ranking"]
            or not 1 <= len(record["window_ids"]) <= 32
        ):
            raise ValueError("invalid evidence")
        for arm in ("pooled", "copy"):
            answer = r[arm]
            ids = answer["token_ids"]
            budget = protocol["paper_max_new_tokens"]
            stops = {1, 50, 106}
            if not (
                0 < len(ids) == answer["generated_tokens"] <= budget
                and not stops.intersection(ids[:-1])
                and (
                    (
                        answer["finish_reason"] == "length"
                        and len(ids) == budget
                        and ids[-1] not in stops
                    )
                    or (answer["finish_reason"] == "eos" and ids[-1] in stops)
                )
                and 0 < answer["prompt_tokens"] <= protocol["max_length"]
            ):
                raise ValueError("invalid generation")


def cluster_interval(cases, left, right):
    """Resample collections jointly, retaining every row of each draw."""
    ids = np.array([c["collection_id"] for c in cases])
    groups, index = np.unique(ids, return_inverse=True)
    if len(groups) == len(ids):
        return None
    delta = [right[c["name"]] - left[c["name"]] for c in cases]
    totals = np.bincount(index, weights=delta)
    counts = np.bincount(index)
    rng = np.random.default_rng(23)
    means = np.empty(10000)
    for start in range(0, len(means), 100):
        picks = rng.integers(len(groups), size=(100, len(groups)))
        means[start : start + 100] = totals[picks].sum(1) / counts[picks].sum(1)
    return {
        "collections": len(groups),
        "ci95": np.percentile(100 * means, [2.5, 97.5]).round(2).tolist(),
    }


def compare(cases, scores):
    expected = {c["name"] for c in cases}
    if not {"copy", "pooled"} <= scores.keys() or any(
        set(values) != expected for values in scores.values()
    ):
        raise ValueError("unmatched rows")
    changes = {}
    for left in scores:
        if left == "copy":
            continue
        a, b = scores[left], scores["copy"]
        changes[left] = dict(
            **ev.q.paired_bootstrap_ci(a, b),
            cluster=cluster_interval(cases, a, b),
            wins=sum(b[i] > a[i] for i in a),
            losses=sum(b[i] < a[i] for i in a),
        )
    return {
        "scores": {
            k: 100 * float(np.mean(list(v.values()))) for k, v in scores.items()
        },
        "copy_minus": changes,
    }


def score(args, target, protocol, cases, directory, scorer):
    receipt = json.loads((directory / "run.json").read_text())
    if (
        receipt["target"] != target
        or receipt["split"] != "test"
        or receipt["size"] != len(cases)
        or receipt["parquet"] != {p.name: span.digest(p) for p in source(args, target)}
        or receipt["protocol"] != json.loads(json.dumps(protocol))
    ):
        raise ValueError("generation receipt does not match the scoring inputs")
    predictions = gather(directory / "predictions", cases)
    evidence = gather(directory / "evidence", cases)
    verify_outputs(cases, predictions, evidence, protocol)
    metrics = ev.pinned_metrics(args.assets / "upstream")
    methods = {}
    if (directory / "qwen.json").exists():
        audit_info = json.loads((directory / "qwen.json").read_text())
        if (
            audit_info["parquet"] != receipt["parquet"]
            or audit_info["protocol"] != receipt["protocol"]
        ):
            raise ValueError("incompatible archived soft arm")
        methods["qwen"] = list(rows(directory / "qwen.jsonl"))
        for c, r in zip(cases, methods["qwen"], strict=True):
            validate_prediction(target, c, r, protocol)
    for arm in ("copy", "pooled"):
        methods[arm] = [
            {**c, **r[arm]} for c, r in zip(cases, predictions, strict=True)
        ]
    table = None
    if protocol["scoring"] == ev.q.CHOICE_SCORING:
        table = scorer.table(directory, [r for rs in methods.values() for r in rs])
    report = {
        "target": target,
        "metric": ev.PRIMARY_METRIC[target],
        "test": len(cases),
        "paper": PUBLISHED[target],
        "evidence": Counter(r["reason"] for r in evidence),
        "budget": protocol["paper_max_new_tokens"],
        "length_stops": {
            k: sum(r["finish_reason"] == "length" for r in rs)
            for k, rs in methods.items()
        },
    }
    for key in ["full", "32"] if target == "narrativeqa" else ["full"]:
        scores = {
            arm: ev.q.per_row_scores(protocol, rs, key, metrics, table)
            for arm, rs in methods.items()
        }
        report[key] = compare(cases, scores)
        if key == "full":
            report["other_metrics"] = supplementary(target, metrics, methods, scores)
        save_batch(
            directory / f"paired-{key}.jsonl",
            [
                dict(
                    name=c["name"],
                    row=c["row"],
                    collection_id=c["collection_id"],
                    reason=evidence[i]["reason"],
                    **{k: scores[k][c["name"]] for k in methods},
                )
                for i, c in enumerate(cases)
            ],
        )
    write(directory / "report.json", report)
    print(json.dumps(report), flush=True)


LABELS = {
    "pv4": "PV4",
    "pmv2": "PMv2",
    "factkg": "FactKG",
    "triviaqa": "TriviaQA",
    "narrativeqa": "NarrativeQA",
    "pubmedqa": "PubMedQA",
    "lamp4": "LaMP-4",
    "lamp7": "LaMP-7",
}
METRICS = {
    "accuracy": "Accuracy",
    "exact_match": "EM",
    "rougeL": "ROUGE-L",
    "accuracy_hard": "Hard accuracy",
    "bleu1": "BLEU-1",
    "bleu4": "BLEU-4",
    "f1": "F1",
    "rouge1": "ROUGE-1",
    "meteor": "METEOR",
}


def summarize(output):
    """Aggregate only completed, matched test splits from the same head."""
    results, heads = {}, set()
    for target, paper in PUBLISHED.items():
        directory = output / target
        path = directory / "report.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        run = json.loads((directory / "run.json").read_text())
        n = ev.EXPECTED_TEST_ROWS[target]
        if not (
            r["target"] == run["target"] == target
            and run["split"] == "test"
            and r["test"] == run["size"] == n == sum(r["evidence"].values())
            and r["full"]["copy_minus"]["pooled"]["rows"] == n
            and r["paper"] == paper
            and r["metric"] == ev.PRIMARY_METRIC[target]
            and r.get("other_metrics", {}).get("paper", {}) == SECONDARY.get(target, {})
        ):
            raise ValueError(f"inconsistent report for {target}")
        heads.add((run["head"], run["threshold"]))
        results[target] = r
    if len(heads) != 1:
        raise ValueError("need completed results from a single head and threshold")
    head, threshold = heads.pop()
    total = sum(r["test"] for r in results.values())
    complete = results.keys() == PUBLISHED.keys()
    report = {
        "complete": complete,
        "rows": total,
        "head": head,
        "threshold": threshold,
        "results": results,
    }
    lines = [
        "# Gemmarilla with a top-two span head",
        "",
        f"{len(results)} of {len(PUBLISHED)} test sets scored, covering {total:,} questions.",
        "",
        (
            "Published scores come from [Memorilla Table 11](https://arxiv.org/html/2610.21375v3#A5.T11). "
            "The paper used Qwen3-8B and 16 soft memory tokens. Both local runs use the same frozen "
            "Gemma 4 E4B reader per task and 16 soft tokens. The head can add one literal excerpt "
            "of up to 32 tokens from the two highest-ranked chunks. A closed gate reuses the pooled answer."
        ),
        "",
        "| Task | Metric | Rows | Published | Pooled | Top two | Δ vs paper | Δ vs pooled [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for target, r in results.items():
        s = r["full"]["scores"]
        change = r["full"]["copy_minus"]["pooled"]
        lo, hi = (
            change["cluster"]["ci95"]
            if change["cluster"]
            else (change["ci_low"], change["ci_high"])
        )
        lines.append(
            f"| {LABELS[target]} | {METRICS[r['metric']]} | {r['test']:,} | {r['paper']:.2f} | "
            f"{s['pooled']:.2f} | {s['copy']:.2f} | {s['copy'] - r['paper']:+.2f} | "
            f"{change['mean_delta']:+.2f} [{lo:+.2f}, {hi:+.2f}] |"
        )
    if complete:
        means = {
            arm: float(np.mean([r["full"]["scores"][arm] for r in results.values()]))
            for arm in ("pooled", "copy")
        }
        means["paper"] = float(np.mean(list(PUBLISHED.values())))
        report["macro"] = means
        lines += [
            "",
            (
                f"Unweighted mean of the eight different task metrics on a 0–100 scale "
                f"is {means['paper']:.2f} published, {means['pooled']:.2f} pooled and "
                f"{means['copy']:.2f} with the head. This descriptive summary gives each task equal weight."
            ),
        ]
    lines += [
        "",
        (
            "Only the two local Gemmarilla arms form the paired comparison above. "
            "Confidence intervals use 10,000 bootstrap draws with seed 23, resampling whole collections "
            "when questions share one. They omit training variance and multiple-comparison corrections. "
            "The paper deltas are descriptive because the backbones, training and prompt budgets differ."
        ),
        "",
        "## Additional Table 11 metrics",
        "",
        "| Task | Metric | Published | Pooled | Top two |",
        "|---|---|---:|---:|---:|",
    ]
    for target, r in results.items():
        extra = r.get("other_metrics", {})
        for k, v in extra.get("paper", {}).items():
            lines.append(
                f"| {LABELS[target]} | {METRICS[k]} | {v:.2f} | "
                f"{extra['pooled'][k]:.2f} | {extra['copy'][k]:.2f} |"
            )
    if "narrativeqa" in results:
        s = results["narrativeqa"]["32"]["scores"]
        lines += [
            "",
            (
                f"NarrativeQA uses 64 new tokens above. Scoring only the first 32 gives "
                f"{s['pooled']:.2f} pooled and {s['copy']:.2f} with the head on ROUGE-L."
            ),
        ]
    lines += [
        "",
        "## Where the excerpt changed scores",
        "",
        (
            "Wins and losses count questions where the top-two answer scored higher or lower than pooled. "
            "A fallback skips the excerpt for an unsupported input. All questions remain in the denominator."
        ),
        "",
        "| Task | Budget | Open | Gate declined | Fallback | Wins | Losses |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t, r in results.items():
        e = r["evidence"]
        opened, declined = e.get("open", 0), e.get("gate", 0)
        ch = r["full"]["copy_minus"]["pooled"]
        lines.append(
            f"| {LABELS[t]} | {r['budget']} | {opened:,} | {declined:,} | "
            f"{r['test'] - opened - declined:,} | {ch['wins']:,} | {ch['losses']:,} |"
        )
    lines += [
        "",
        f"Frozen span head SHA-256 `{head}` with threshold `{threshold}`.",
        "",
    ]
    write(output / "summary.json", report)
    path = output / "REPORT.md"
    path.with_suffix(".tmp").write_text("\n".join(lines))
    path.with_suffix(".tmp").replace(path)
    print(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["audit", "run", "score", "report"])
    for k in (
        "assets",
        "archive",
        "encoder",
        "decoder",
        "bundle",
        "head",
        "vectors",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=k == "output")
    p.add_argument("--targets", default=",".join(PUBLISHED))
    p.add_argument("--batch", type=int, default=64)
    p.add_argument(
        "--evidence-only",
        action="store_true",
        help="Save evidence batches and defer decoding until a subsequent run",
    )
    args = p.parse_args()
    if args.action == "report":
        summarize(args.output)
        return
    if not args.assets:
        p.error("--assets required for audit, run and score")
    targets = args.targets.split(",")
    if not set(targets) <= PUBLISHED.keys() or args.batch < 1:
        p.error("invalid targets or batch")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action == "run":
        if not all([args.encoder, args.bundle, args.head, args.vectors]):
            p.error("run requires encoder, bundle, head and vectors")
        if not args.evidence_only and not args.decoder:
            p.error("run requires decoder unless --evidence-only is set")
        run(args, targets)
        return
    scorer = ev.ChoiceScorer(args.assets / "models/qwen3-embedding-4b")
    for target in targets:
        directory = args.output / target
        directory.mkdir(exist_ok=True)
        cases = references(args, target)
        protocol = ev.target_protocol(target, args.assets / "upstream")
        if args.action == "audit":
            if not args.archive:
                p.error("audit requires archive")
            audit(args, target, protocol, cases, directory)
        else:
            score(args, target, protocol, cases, directory, scorer)


if __name__ == "__main__":
    main()
