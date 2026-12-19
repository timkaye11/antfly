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

"""Fit semantic verification on real QA proposals, preserving the frozen span head."""

import argparse
import json
import math
import random
import re
import string
import time
from pathlib import Path

import gemma_copy_study as study
import gemma_evidence as ev
import gemma_span_copy as copy
import torch
from safetensors.torch import load_file, save_file

SEED = 771
normalize = study.gsm.normalize_answer


def sample_train(args, tok, reserved):
    """Skip old span training IDs and questions or collections reserved for evaluation."""
    names = {
        r["name"]
        for part in ("train", "calibration")
        for r in study.read_rows(args.study / "cache" / part / "index.jsonl")
    }
    names.update(r["name"] for r in study.read_rows(args.study / "gate.jsonl"))
    questions = {r["question"].strip().casefold() for r in reserved}
    collections = {tuple(sorted(r["documents"])) for r in reserved}
    result = []
    for task in study.TASKS:
        rows = study.read_rows(args.examples / f"{task}.jsonl")
        random.Random(f"{SEED}:{task}").shuffle(rows)
        count = 0
        for r in rows:
            if r["split"] != "train" or r["heldout"] or r["name"] in names:
                continue
            docs = tuple(sorted(r["documents"]))
            q = r["question"].strip().casefold()
            if (
                not q
                or not normalize(r["answer"])
                or docs in collections
                or q in questions
            ):
                continue
            if (
                not 1 <= len(docs) <= 2
                or any(not 1 <= len(tok.encode(d)) <= 512 for d in docs)
                or len(tok.encode(q)) > 236
            ):
                continue
            result.append(
                {k: r[k] for k in ("name", "source", "question", "documents", "answer")}
            )
            collections.add(docs)
            questions.add(q)
            count += 1
            if count == args.per_task:
                break
        if count != args.per_task:
            raise ValueError(f"too few eligible {task} rows")
        print(task, count, flush=True)
        del rows
    random.Random(SEED).shuffle(result)
    return result


def remove_support(case, x):
    """Same query, same collection, with all literal reference passages removed."""
    answer = normalize(case["answer"])
    if not answer or len(case["documents"]) < 2:
        return None
    keep = [
        i
        for i, d in enumerate(case["documents"])
        if (" " + answer + " ") not in (" " + normalize(d) + " ")
        and case["answer"].casefold() not in d.casefold()
    ]
    if not keep or len(keep) == len(case["documents"]):
        return None
    return {
        **case,
        "documents": [case["documents"][i] for i in keep],
        "answer": None,
    }, x[[0, *[i + 1 for i in keep]]]


def controls(cases, xs):
    for c, x in zip(cases, xs, strict=True):
        yield {**c, "kind": "original"}, x
    for c, x in zip(cases, xs, strict=True):
        removed = remove_support(c, x)
        if removed:
            reduced, vec = removed
            yield {**reduced, "kind": "removed"}, vec
    for c, x in ev.rotated(cases, xs):
        yield {**c, "kind": "rotated"}, x


def inputs(args, tok):
    # Extend the exact original draws, keeping the next collections untouched for audit.
    splits = study.validation(
        args.data, 316, {"dev": 96, "validation": 192, "audit": 192}
    )
    for name in ("dev", "validation"):
        if study.read_rows(args.study / f"{name}.jsonl") != splits[name]:
            raise ValueError("different validation draw")
    training = sample_train(args, tok, [r for rows in splits.values() for r in rows])
    embedder = ev.store.OfficialEmbedder.load(args.encoder, device="cuda")
    for name, cases in (
        ("train", training),
        ("dev", splits["dev"]),
        ("validation", splits["validation"]),
        ("audit", splits["audit"]),
    ):
        if name in ("dev", "validation"):
            _, xs = study.load_inputs(args.study, name)
        else:
            xs = study.pool(embedder, cases)
        if name != "train":
            eligible = [
                (r, x)
                for c, x in zip(cases, xs, strict=True)
                for r in study.unambiguous([c])
            ]
            cases, xs = zip(*eligible, strict=True)
        print("pooled", name, len(cases), flush=True)
        yield name, list(controls(cases, xs))
    # Same controlled tasks as the earlier evidence verifier.
    cases = list(ev.groups(9417, 100, held=True))
    yield (
        "paired",
        [
            ({**c, "kind": "original"}, x)
            for c, x in zip(cases, study.pool(embedder, cases), strict=True)
        ],
    )
    cases, xs = study.load_inputs(args.study, "challenge")
    yield (
        "dispatch",
        [
            (
                {
                    **c,
                    "kind": "original",
                    "answer": None if c["answer"] == "UNKNOWN" else c["answer"],
                },
                x,
            )
            for c, x in zip(cases, xs, strict=True)
        ],
    )


def representation(p, states, s, e):
    """Question-conditioned states at the answer and on the surrounding passage."""
    a, b = p["start"], p["end"]
    values = states.float()
    p["confidence"] = [
        float(s.log_softmax(0)[a]),
        float(e.log_softmax(0)[b - 1]),
        math.log(b - a),
        math.log(len(s)),
    ]
    return torch.cat([values[a:b].mean(0), values.mean(0)]).half()


@torch.inference_mode()
def collect(args, *, top_k=1, examples_by_split=inputs):
    args.work.mkdir(parents=True, exist_ok=False)
    source = args.study / "dual"
    head, _ = copy.load_head(source, args.encoder)
    tok = copy.tokenizer(args.encoder)
    model = copy.encoder(args.encoder)
    head.cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.monotonic()
    manifest = {
        "head": copy.digest(source / "span-head.safetensors"),
        "seed": SEED,
        "files": {},
    }
    manifest["top_k"] = top_k
    for split, examples in examples_by_split(args, tok):
        rows = []
        hidden = []

        def capture(p, states, s, e, hidden=hidden):
            p["index"] = len(hidden)
            hidden.append(representation(p, states, s, e))

        for i in range(0, len(examples), 48):
            chunk = examples[i : i + 48]
            proposals = ev.propose(
                tok,
                model,
                head,
                *zip(*chunk, strict=True),
                capture=capture,
                top_k=top_k,
            )
            for (c, _), ps in zip(chunk, proposals, strict=True):
                rows.append({**c, "proposals": ps})
            if i % 960 == 0:
                print(
                    split,
                    len(rows),
                    "/",
                    len(examples),
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
        path = args.work / f"{split}.jsonl"
        study.write_rows(path, rows)
        tensors = args.work / f"{split}.safetensors"
        save_file({"hidden": torch.stack(hidden)}, tensors)
        for f in (path, tensors):
            manifest["files"][f.name] = copy.digest(f)
        print(
            "done",
            split,
            len(rows),
            len(hidden),
            round(time.monotonic() - started, 1),
            flush=True,
        )
    (args.work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


SCHEMA = "antfly.gemmarilla.semantic.v1"
MODES = ("lexical", "confidence", "semantic")
DIMS = {"lexical": 9, "confidence": 13, "semantic": 13 + 2048}
LIMIT = 0.05


def load(work, split, source):
    meta = json.loads((work / "manifest.json").read_text())
    if meta["head"] != copy.digest(source / "span-head.safetensors"):
        raise ValueError("unexpected proposal head")
    rows = work / f"{split}.jsonl"
    tensors = work / f"{split}.safetensors"
    for p in (rows, tensors):
        if copy.digest(p) != meta["files"][p.name]:
            raise ValueError("feature digest mismatch")
    records = study.read_rows(rows)
    hidden = load_file(tensors)["hidden"]
    ids = [p["index"] for r in records for p in r["proposals"]]
    if (
        ids != list(range(len(ids)))
        or hidden.shape != (len(ids), 2048)
        or not torch.isfinite(hidden).all()
    ):
        raise ValueError("invalid contextual feature rows")
    return records, hidden


def matrix(rows, hidden, *, labels=True):
    # The lexical and confidence controls use exactly the same span candidates.
    values, indices, targets, categories = [], [], [], []
    for row in rows:
        for p in row["proposals"]:
            if not ev.valid(row, p):
                continue
            values.append(ev.features(row, p) + p["confidence"])
            indices.append(p["index"])
            if not labels:
                continue
            hit = ev.correct(row, p["answer"])
            targets.append(float(hit))
            categories.append("positive" if hit else row["kind"])
    x = torch.cat([torch.tensor(values), hidden[indices].float()], dim=1)
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite features")
    return x, indices, torch.tensor(targets), categories


def weights(categories):
    # Equal total weight for hits and misses. Actual wrong proposals on the
    # original query get more weight than the easier rotated negatives.
    from collections import Counter

    counts = Counter(categories)
    shares = {"positive": 0.5, "original": 0.3, "removed": 0.15, "rotated": 0.05}
    if counts.keys() != shares.keys():
        raise ValueError("need real hits, real misses and both controls")
    return torch.tensor([len(categories) * shares[c] / counts[c] for c in categories])


class Verifier(torch.nn.Module):
    def __init__(self, mode, extra=0):
        super().__init__()
        self.dim = DIMS[mode] + extra
        self.base_dim = min(self.dim, 13 + extra)
        self.register_buffer("center", torch.zeros(self.dim))
        self.register_buffer("scale", torch.ones(self.dim))
        self.base = torch.nn.Sequential(
            torch.nn.Linear(self.base_dim, 32),
            torch.nn.GELU(),
            torch.nn.Linear(32, 1),
        )
        self.semantic = None
        if mode == "semantic":
            self.semantic = torch.nn.Sequential(
                torch.nn.Dropout(0.35),
                torch.nn.Linear(2048, 32),
                torch.nn.GELU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(32, 1),
            )

    def forward(self, x):
        z = ((x[:, : self.dim] - self.center) / self.scale).clamp(-6, 6)
        score = self.base(z[:, : self.base_dim])
        if self.semantic is not None:
            score = score + self.semantic(z[:, self.base_dim :])
        return score.flatten()


def learn(mode, inputs, extra=0):
    x, _, y, categories = inputs
    w = weights(categories)
    torch.manual_seed(SEED)
    model = Verifier(mode, extra)
    model.center.copy_(x[:, : model.dim].mean(0))
    model.scale.copy_(x[:, : model.dim].std(0).clamp_min(1e-5))
    optim = torch.optim.AdamW(
        [
            {"params": model.base.parameters(), "lr": 0.004},
            *(
                [{"params": model.semantic.parameters(), "lr": 0.00025}]
                if model.semantic is not None
                else []
            ),
        ],
        weight_decay=0.02,
    )
    generator = torch.Generator().manual_seed(SEED)
    for epoch in range(12):
        total = 0.0
        for idx in torch.randperm(len(y), generator=generator).split(256):
            optim.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(x[idx]), y[idx], weight=w[idx]
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            optim.step()
            total += loss.item() * len(idx)
        print(mode, epoch, round(total / len(y), 5), flush=True)
    return model.eval()


@torch.inference_mode()
def rank(rows, inputs, model):
    x, indices, _, _ = inputs
    scores = model(x)
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite verifier scores")
    by_id = dict(zip(indices, scores.tolist(), strict=True))
    return [
        sorted(
            (
                {**p, "score": by_id[p["index"]]}
                for p in row["proposals"]
                if p["index"] in by_id
            ),
            key=lambda p: -p["score"],
        )
        for row in rows
    ]


def decision(options, cutoff):
    p, reason = ev.short_answer(*ev.select(options, cutoff))
    return (p["answer"] if p else None), reason


def calibrate(rows, ranked):
    # Tune on dev only. Treat a wrong answer and a correct answer symmetrically.
    from collections import Counter

    sizes = Counter(r["kind"] for r in rows)
    if not all(sizes[k] for k in ("original", "removed", "rotated")):
        raise ValueError("incomplete controls")
    best = None
    outcomes = [
        [(p, ev.correct(r, p["answer"])) for p in opts]
        for r, opts in zip(rows, ranked, strict=True)
    ]
    for step in range(-100, 201):
        cutoff = step / 20
        correct = wrong = 0
        errors = Counter()
        for row, opts, pairs in zip(rows, ranked, outcomes, strict=True):
            value, _ = decision(opts, cutoff)
            if value is not None:
                if row["kind"] != "original":
                    errors[row["kind"]] += 1
                elif pairs[0][1]:
                    correct += 1
                else:
                    wrong += 1
        rates = {k: errors[k] / sizes[k] for k in ("removed", "rotated")}
        if max(rates.values()) <= LIMIT:
            key = (correct - wrong, correct, -sum(errors.values()), cutoff)
            if best is None or key > best[0]:
                best = (
                    key,
                    {
                        "threshold": cutoff,
                        "hits": correct,
                        "wrong": wrong,
                        "false_rates": rates,
                        "sizes": dict(sizes),
                    },
                )
    if best is None:
        raise ValueError("no cutoff met control limits")
    return best[1]


def fit(args):
    from collections import Counter

    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    rows, h = load(args.work, "train", args.study / "dual")
    dev, d = load(args.work, "dev", args.study / "dual")
    inputs = matrix(rows, h)
    held = matrix(dev, d)
    metadata = {
        "schema": SCHEMA,
        "cache_sha256": copy.digest(args.work / "manifest.json"),
        "head_sha256": copy.digest(args.study / "dual/span-head.safetensors"),
        "seed": SEED,
        "training_candidates": dict(Counter(inputs[-1])),
        "profiles": {},
    }
    for mode in MODES:
        model = learn(mode, inputs)
        path = out / f"{mode}.safetensors"
        save_file(model.state_dict(), path)
        stats = calibrate(dev, rank(dev, held, model))
        print(mode, stats, flush=True)
        metadata["profiles"][mode] = {**stats, "sha256": copy.digest(path)}
    (out / "freeze.json").write_text(json.dumps(metadata, indent=2) + "\n")


def restore(out, source):
    meta = json.loads((out / "freeze.json").read_text())
    if meta["schema"] != SCHEMA or meta["head_sha256"] != copy.digest(
        source / "span-head.safetensors"
    ):
        raise ValueError("wrong verifier or span weights")
    models = {}
    for mode in MODES:
        m = meta["profiles"][mode]
        path = out / f"{mode}.safetensors"
        if copy.digest(path) != m["sha256"] or not math.isfinite(m["threshold"]):
            raise ValueError("bad verifier metadata")
        net = Verifier(mode)
        net.load_state_dict(load_file(path))
        models[mode] = net.eval(), m["threshold"]
    return models


def stats(rows):
    result = {}
    for key in rows[0]["predictions"]:
        correct = wrong = 0
        for r in rows:
            value = r["predictions"][key]
            if value is not None:
                if ev.correct(r, value):
                    correct += 1
                else:
                    wrong += 1
        total = correct + wrong
        result[key] = {
            "correct": correct,
            "wrong": wrong,
            "abstain": len(rows) - total,
            "precision": correct / total if total else None,
            "coverage": total / len(rows),
        }
    return result


def paired(
    records, candidate="semantic", baselines=("lexical", "confidence", "strict")
):
    import numpy as np

    # Delta in correct answers and in net utility per 100 original queries.
    draws = np.random.default_rng(SEED).integers(0, len(records), (10000, len(records)))

    def scores(mode):
        hits = [ev.correct(r, r["predictions"][mode]) for r in records]
        answered = [r["predictions"][mode] is not None for r in records]
        return np.array(hits, dtype=float), np.array(hits, dtype=float) * 2 - np.array(
            answered, dtype=float
        )

    result = {}
    for baseline in baselines:
        values = {}
        for key, new, old in zip(
            ("correct", "net"), scores(candidate), scores(baseline), strict=True
        ):
            diff = (new - old) * 100
            low, high = np.quantile(diff[draws].mean(axis=1), (0.025, 0.975))
            values[key] = [float(v) for v in (diff.mean(), low, high)]
        result[baseline] = values
    return result


def candidate_recall(rows):
    """Lexical opportunities, independent of verifier decisions and scores."""
    from collections import Counter

    # Same normalization as exact_match, vectorized for full passages.
    punctuation = str.maketrans("", "", string.punctuation)

    def contains(d, reference):
        text = re.sub(r"\b(a|an|the)\b", " ", d.lower().translate(punctuation))
        return f" {reference} " in " " + " ".join(text.split()) + " "

    counts = Counter()
    for row in rows:
        if row["kind"] != "original" or row["answer"] is None:
            continue
        reference = normalize(row["answer"])
        if not reference:
            counts["empty_reference"] += 1
            continue
        counts["rows"] += 1
        docs = {p["doc"] for p in row["proposals"]}
        if len(docs) != min(len(row["documents"]), 2):
            counts["incomplete_proposals"] += 1
        hit = {i for i, d in enumerate(row["documents"]) if contains(d, reference)}
        counts["any_doc"] += bool(hit)
        counts["proposed_doc"] += bool(hit & docs)
        counts["proposed"] += any(
            ev.correct(row, p["answer"]) for p in row["proposals"]
        )
    return dict(counts)


def evaluate(args):
    meta = json.loads((args.output / "freeze.json").read_text())
    if meta["cache_sha256"] != copy.digest(args.work / "manifest.json"):
        raise ValueError("wrong feature cache")
    source = args.study / "dual"
    models = restore(args.output, source)
    original = {
        k: ev.load_verifier(args.previous / k, args.study) for k in ("strict", "entity")
    }
    summary = {}
    for split in ("validation", "audit", "paired", "dispatch"):
        rows, h = load(args.work, split, source)
        inputs = matrix(rows, h, labels=False)
        ranked = {mode: rank(rows, inputs, net) for mode, (net, _) in models.items()}
        records = []
        for i, r in enumerate(rows):
            predictions = {
                "margin": ev.compare(r, original["strict"])["predictions"]["margin"]
            }
            for mode, profile in original.items():
                predictions[mode] = ev.compare(r, profile)["predictions"]["verified"]
            for mode, (_, threshold) in models.items():
                predictions[mode] = decision(ranked[mode][i], threshold)[0]
            records.append(
                {k: r[k] for k in ("name", "kind", "source", "answer")}
                | {"predictions": predictions}
            )
        study.write_rows(args.output / f"{split}.jsonl", records)
        groups = {}
        for r in records:
            kind = r["kind"]
            if kind == "original":
                kind = "present" if r["answer"] is not None else "missing"
                groups.setdefault(r["source"], []).append(r)
            groups.setdefault(kind, []).append(r)
        summary[split] = {key: stats(rows) for key, rows in groups.items()}
        if split in ("validation", "audit"):
            summary[split]["reference_counts"] = candidate_recall(rows)
            summary[split]["paired_delta"] = paired(groups["present"])
            auc = {}
            for mode, out in ranked.items():
                pairs = [
                    (opt["score"], int(ev.correct(r, opt["answer"])))
                    for r, opts in zip(rows, out, strict=True)
                    if r["kind"] == "original"
                    for opt in opts
                ]
                auc[mode] = ev.span.roc_auc(
                    [score for score, label in pairs if label],
                    [score for score, label in pairs if not label],
                )
            summary[split]["candidate_auc"] = auc
        print(split, json.dumps(summary[split]["present"]))
    (args.output / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


@torch.inference_mode()
def ask(args):
    source = args.study / "dual"
    models = restore(args.output, source)
    head, _ = copy.load_head(source, args.encoder)
    tok = copy.tokenizer(args.encoder)
    torch.backends.cuda.matmul.allow_tf32 = False
    embedder = ev.store.OfficialEmbedder.load(args.encoder, device="cuda")
    head.cuda()
    times = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        result = extract(
            args.question, args.documents, embedder, head, tok, models[args.profile]
        )
        times.append(round((time.perf_counter() - start) * 1000, 3))
    if args.repeat > 1:
        result["request_ms"] = times
    print(json.dumps(result, ensure_ascii=False))


def extract(question, documents, embedder, head, tok, profile):
    row = {"documents": documents, "question": question}
    xs = study.pool(embedder, [row])
    hidden = []

    def capture(p, states, s, e):
        p["index"] = len(hidden)
        hidden.append(representation(p, states, s, e))

    row["proposals"] = next(
        ev.propose(tok, embedder.text_model, head, [row], xs, capture=capture)
    )
    if not any(ev.valid(row, p) for p in row["proposals"]):
        return {"answer": "UNKNOWN", "reason": "fragment"}
    inputs = matrix([row], torch.stack(hidden), labels=False)
    net, threshold = profile
    ranked = rank([row], inputs, net)[0]
    answer, reason = decision(ranked, threshold)
    result = {
        "answer": answer or "UNKNOWN",
        "reason": reason,
        "threshold": threshold,
        "score": ranked[0]["score"],
    }
    if answer:
        result["evidence"] = {
            k: ranked[0][k] for k in ("doc", "start", "end", "offset")
        }
    return result


def top_answers(tok, source, start, end, limit=10):
    """Raw within-passage ranks. Rejected fragments still consume a rank."""
    ids = tok.encode(source)
    logits = start[:, None] + end[None, :]
    mask = torch.ones_like(logits, dtype=torch.bool).triu().tril(copy.MAX_SPAN - 1)
    order = (
        logits.masked_fill(~mask, -torch.inf)
        .flatten()
        .argsort(descending=True, stable=True)
    )
    for ix in order[:limit].tolist():
        a, b = divmod(ix, len(start))
        if a > b or b - a >= copy.MAX_SPAN:
            break
        literal = tok.decode(ids[a : b + 1])
        before = tok.decode(ids[:a])
        ans = literal.strip(" \r\n\t")
        if ans and source.startswith(before + literal):
            at = len((before + literal[: literal.index(ans)]).encode())
            if (
                ev.whole(source.encode(), at, at + len(ans.encode()))
                and ev.short_answer({"answer": ans}, "supported")[0]
            ):
                yield ans
                continue
        yield None


@torch.inference_mode()
def coverage(args):
    """Diagnostic only. Do not use reference ranks for selection."""
    source = args.study / "dual"
    rows, _ = load(args.work, "audit", source)
    rows = [r for r in rows if r["kind"] == "original"]
    head, _ = copy.load_head(source, args.encoder)
    head.cuda()
    tok = copy.tokenizer(args.encoder)
    model = copy.encoder(args.encoder)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = []
    for i in range(0, len(rows), 48):
        part = rows[i : i + 48]
        xs = []
        for r in part:
            if len(r["proposals"]) != min(2, len(r["documents"])):
                raise ValueError("missing retrieved passage")
            # Replay the exact cached retrieval scores, ignoring unselected docs.
            x = torch.full((1 + len(r["documents"]), 1), -2.0, dtype=torch.float64)
            x[0] = 1
            for proposal in r["proposals"]:
                x[1 + proposal["doc"]] = proposal["similarity"]
            xs.append(x)
        captured = []

        def capture(p, states, start, end, captured=captured):
            captured.append((start, end))

        opts = list(ev.propose(tok, model, head, part, xs, capture=capture))
        it = iter(captured)
        for r, options in zip(part, opts, strict=True):
            if [(p["doc"], p["answer"]) for p in options] != [
                (p["doc"], p["answer"]) for p in r["proposals"]
            ]:
                raise ValueError("span replay changed")
            ranks = []
            for p in options:
                answers = top_answers(tok, r["documents"][p["doc"]], *next(it))
                ranks.append(
                    next(
                        (n for n, a in enumerate(answers, 1) if ev.correct(r, a)), None
                    )
                )
            out.append({"name": r["name"], "ranks": ranks})
    study.write_rows(args.output, out)
    for k in (1, 3, 5, 10):
        print(
            k,
            len(rows),
            sum(any(rank and rank <= k for rank in r["ranks"]) for r in out),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("collect", "fit", "evaluate", "ask", "coverage"):
        p = sub.add_parser(cmd)
        paths = ["study"]
        if cmd != "ask":
            paths.append("work")
        if cmd != "collect":
            paths.append("output")
        if cmd in ("collect", "ask", "coverage"):
            paths.append("encoder")
        if cmd == "collect":
            paths.extend(["data", "examples"])
            p.add_argument("--per-task", type=int, default=2000)
        if cmd == "evaluate":
            paths.append("previous")
        if cmd == "ask":
            p.add_argument("--profile", choices=MODES, default="semantic")
            p.add_argument(
                "--repeat",
                type=int,
                default=1,
                help="reuse loaded weights and time each end-to-end extraction",
            )
            p.add_argument("question")
            p.add_argument("documents", nargs="+")
        for key in paths:
            p.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    if getattr(args, "repeat", 1) < 1 or getattr(args, "per_task", 1) < 1:
        parser.error("counts must be positive")
    {
        "collect": collect,
        "fit": fit,
        "evaluate": evaluate,
        "ask": ask,
        "coverage": coverage,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
