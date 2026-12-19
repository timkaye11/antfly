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

"""Offline, matched validation of optional Gemmarilla evidence windows."""

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import gemma_soft_memory as gsm
import gemma_span_copy as g
import gemma_vector_store as vs
import torch
from safetensors.torch import load_file, save_file

TASKS = ("triviaqa", "squad_v2", "drop")


def validation(data, seed, counts):
    import pyarrow.parquet as pq

    out = {key: [] for key in counts}
    for task in TASKS:
        files = sorted((data / task).glob("validation-*.parquet"))
        samples = []
        offset = 0
        for file in files:
            table = pq.ParquetFile(file)
            for batch in table.iter_batches(
                512, columns=["question", "answer", "documents"]
            ):
                for row in batch.to_pylist():
                    samples.append(
                        dict(row, name=f"{task}-validation-{offset}", source=task)
                    )
                    offset += 1
        random.Random(f"{seed}:{task}").shuffle(samples)
        seen = set()
        for split, n in counts.items():
            taken = 0
            while taken < n:
                if not samples:
                    raise ValueError(
                        f"not enough distinct {task} validation collections"
                    )
                row = samples.pop()
                key = tuple(row["documents"])
                if not key or key in seen or not row["answer"].strip() or not all(key):
                    continue
                seen.add(key)
                out[split].append(row)
                taken += 1
        print(task, len(seen), flush=True)
        del samples
    return out


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def pool(embedder, cases):
    questions = [c["question"] for c in cases]
    documents = [d for c in cases for d in c["documents"]]
    rows = []
    for kind, texts in [("question", questions), ("document", documents)]:
        # Keep long TriviaQA collections bounded during tokenization.
        batches = []
        for i in range(0, len(texts), 4096):
            x, _, flags, _, _ = embedder.embed_texts(
                kind, texts[i : i + 4096], 8192, 64
            )
            if any(flags):
                raise ValueError("truncated inputs")
            batches.append(x.half())
            if len(texts) > 4096:
                print(kind, min(len(texts), i + 4096), "/", len(texts), flush=True)
        rows.append(torch.cat(batches))
    q, d = rows
    lengths = [len(c["documents"]) for c in cases]
    return [
        torch.cat([query[None], docs])
        for query, docs in zip(q, d.split(lengths), strict=True)
    ]


def prepare(args):
    args.work.mkdir(parents=True, exist_ok=True)
    samples = validation(args.data, args.seed, {"dev": 96, "validation": 192})
    model = vs.OfficialEmbedder.load(args.encoder, device="cuda")
    for split, cases in samples.items():
        write_rows(args.work / f"{split}.jsonl", cases)
        vectors = pool(model, cases)
        save_file({"vectors": torch.cat(vectors)}, args.work / f"{split}.safetensors")
        print(split, len(cases), sum(len(x) for x in vectors), flush=True)


def load_inputs(work, split):
    cases = read_rows(work / f"{split}.jsonl")
    x = load_file(work / f"{split}.safetensors")["vectors"].float()
    return cases, x.split([len(c["documents"]) + 1 for c in cases])


def gate_inputs(record, x):
    scores = (x[1:].double() @ x[0].double()).sort(descending=True).values
    return [
        record["margin"],
        float(scores[0]),
        float(scores[0] - scores[min(1, len(scores) - 1)]),
        float(x[record["document"] + 1].double() @ x[0].double()),
        record["token_end"] - record["token_start"],
        len(record["window_ids"]),
        float(any(c in "0123456789" for c in record["span_text"])),
        float(len(scores) == 1),
    ]


def prompt_ids(tok, prompt, question, record=None):
    text = gsm.render_prompt(
        tok,
        question,
        16,
        tok.decode([258880]),
        system=prompt["system"],
        suffix=prompt["suffix"],
    )

    def tokens(t):
        return tok.encode(t, add_special_tokens=False)

    if record is not None:
        left, right = text.split("<|turn>user\n")
        ids = record["window_ids"]
        if tok.decode(ids) != record["window_text"]:
            raise ValueError("evidence tokenizer mismatch")
        out = (
            tokens(left + "<|turn>user\nSource excerpt:\n")
            + ids
            + tokens("\n\n" + right)
        )
    else:
        out = tokens(text)
    if len(out) > prompt["max_length"] or out.count(258880) != 16:
        raise ValueError("invalid memory prompt")
    return out


def model_and_tokenizer(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .to("cuda", non_blocking=True)
    )
    text, _, _, pad = gsm.decoder_parts(model)
    return SimpleNamespace(
        text=text,
        models={"decoder": model},
        pad_id=pad,
        eos_ids={1, 50, 106},
        device=torch.device("cuda:0"),
    ), tok


def generate(trainer, tok, prompt, cases, memories, records, batch_size):
    from gemma_soft_eval import greedy_batch

    outputs = []
    for i in range(0, len(cases), batch_size):
        prompts = [
            prompt_ids(tok, prompt, c["question"], r)
            for c, r in zip(
                cases[i : i + batch_size], records[i : i + batch_size], strict=True
            )
        ]
        batch = torch.stack(memories[i : i + batch_size]).cuda()
        predictions = greedy_batch(trainer, prompts, prompt["max_new_tokens"], batch)
        for ids, stop in predictions:
            outputs.append((tok.decode(ids, skip_special_tokens=True).strip(), stop))
        print("generated", len(outputs), "/", len(cases), flush=True)
    return outputs


@torch.inference_mode()
def evaluate(args, decoder=None):
    from browser_examples import memory_rows

    trainer, tok = decoder or (None, None)
    torch.backends.cuda.matmul.allow_tf32 = False
    for split in args.splits:
        print("starting", args.run, split, flush=True)
        cases, vectors = load_inputs(args.work, split)
        root = args.work / args.run
        root.mkdir(exist_ok=True)
        if (root / f"{split}.jsonl").exists():
            raise FileExistsError(root / f"{split}.jsonl")
        reader_hash, memories = memory_rows(args.reader, True, vectors)
        prompt = json.loads((args.reader / "prompts.json").read_text())["triviaqa"]
        if split == "challenge":
            prompt["suffix"] = (
                "\nReturn only the requested value exactly as written. If absent, return UNKNOWN."
            )
            prompt["max_new_tokens"] = 20
        records = list(g.predict(args.encoder, args.head, cases, vectors))
        print(
            "proposed",
            len(records),
            "open",
            sum(r["open"] for r in records),
            flush=True,
        )
        if trainer is None:
            trainer, tok = model_and_tokenizer(args.decoder)
            print("decoder loaded", flush=True)
        baseline = args.work / "first" / f"{split}.jsonl"
        if args.run != "first" and baseline.exists():
            rows = read_rows(baseline)
            if [r["name"] for r in rows] != [c["name"] for c in cases] or any(
                r["reader"] != reader_hash for r in rows
            ):
                raise ValueError("unmatched baseline")
            soft = [(r["soft"], r["soft_stop"]) for r in rows]
        else:
            soft = generate(
                trainer, tok, prompt, cases, memories, [None] * len(cases), args.batch
            )
        always = generate(trainer, tok, prompt, cases, memories, records, args.batch)
        rows = []
        for c, x, r, (a, sa), (b, sb) in zip(
            cases, vectors, records, soft, always, strict=True
        ):
            rows.append(
                {
                    "name": c["name"],
                    "source": c["source"],
                    "answer": c["answer"],
                    "reader": reader_hash,
                    "soft": a,
                    "soft_stop": sa,
                    "always": b,
                    "always_stop": sb,
                    "gated": b if r["open"] else a,
                    "record": r,
                    "features": gate_inputs(r, x),
                }
            )
        write_rows(root / f"{split}.jsonl", rows)
        if split == "gate":
            freeze(args)
        print(split, summary(rows), flush=True)
    return trainer, tok


def summary(rows):
    out = {}
    for task in sorted({r["source"] for r in rows}):
        subset = [r for r in rows if r["source"] == task]
        out[task] = {
            arm: sum(gsm.exact_match(r[arm], r["answer"]) for r in subset)
            for arm in ("soft", "gated", "always")
        }
    return out


def contrasts(seed, count, *, challenge):
    """Paired competing facts, with new entities and wording in the challenge set."""
    rng = random.Random(seed)
    for i in range(count):

        def label():
            return "".join(
                rng.choice("bcdfghjklmnpqrstvwxyz") + rng.choice("aeiou")
                for _ in range(3)
            ).title()

        def values():
            return (
                label(),
                f"{label()} {label()}",
                f"{rng.randrange(1000, 95000):,}",
                f"{rng.randint(1990, 2025)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                f"{rng.choice('JHKT')}{rng.randrange(10000, 99999)}",
            )

        a, b = values(), values()
        while any(x == y for x, y in zip(a, b, strict=True)):
            b = values()
        index = 1 + i % 4

        def describe(row):
            site, who, quantity, date, code = row
            if challenge:
                return f"{date} dispatch log, {site}. The consignment of {quantity} boxes went out under tracking number {code}. The supervisor was {who}."
            template = rng.choice(
                [
                    "At {0}, {1} supervised a shipment of {2} boxes on {3}. The tracking number was {4}.",
                    "Tracking number {4} belongs to {0}. On {3} the supervisor {1} shipped {2} boxes from there.",
                    "{0} shipping register. Supervisor {1}. Boxes shipped {2}. Date {3}. Tracking number {4}.",
                ]
            )
            return template.format(*row)

        docs = [describe(a), describe(b)]
        rng.shuffle(docs)
        missing = i % 5 == 0
        site = label() if missing else a[0]
        while missing and any(site in d for d in docs):
            site = label()
        field = ("supervisor", "box count", "shipment date", "tracking number")[
            index - 1
        ]
        question = (
            f"Give the {field} for {site}."
            if challenge
            else rng.choice(
                [
                    f"What was the {field} at {site}?",
                    f"For {site}, what is the {field}?",
                    (
                        f"Who supervised shipping at {site}?",
                        f"How many boxes did {site} ship?",
                        f"When did {site} send the shipment?",
                        f"Which tracking number was assigned to {site}?",
                    )[index - 1],
                ]
            )
        )
        yield {
            "name": f"dispatch-{seed}-{i}",
            "question": question,
            "documents": docs,
            "kind": "negative" if missing else "positive",
            "source": "dispatch",
            "answer": "UNKNOWN" if missing else a[index],
            "field": field,
        }


def reserve(args):
    used = {
        r["name"]
        for split in ["train", "calibration"]
        for r in read_rows(args.previous / split / "index.jsonl")
    }
    cases = []
    for task in TASKS:
        rows = read_rows(args.examples / f"{task}.jsonl")
        random.Random(f"gate:{args.seed}:{task}").shuffle(rows)
        eligible = [
            r
            for r in rows
            if r["split"] == "train"
            and r["name"] not in used
            and not r["heldout"]
            and r["answer"].strip()
        ]
        if len(eligible) < 320:
            raise ValueError(f"too few reserved training examples for {task}")
        cases.extend(
            {k: r[k] for k in ("name", "question", "documents", "answer", "source")}
            for r in eligible[:320]
        )
    write_rows(args.work / "gate.jsonl", cases)
    write_rows(args.work / "dispatch.jsonl", contrasts(1234, 3200, challenge=False))
    write_rows(args.work / "challenge.jsonl", contrasts(9876, 160, challenge=True))


def extra_inputs(args):
    model = vs.OfficialEmbedder.load(args.encoder, device="cuda")
    for split in ("gate", "challenge"):
        cases = read_rows(args.work / f"{split}.jsonl")
        vectors = pool(model, cases)
        save_file({"vectors": torch.cat(vectors)}, args.work / f"{split}.safetensors")
        print(split, len(cases), flush=True)


def utility(prediction, answer):
    return (gsm.exact_match(prediction, answer) + gsm.token_f1(prediction, answer)) / 2


def fit_gain(rows, head_hash):
    """Ridge regression on paired changes in decoder answer quality, ties included."""
    x = torch.tensor([row["features"] for row in rows], dtype=torch.float64)
    y = torch.tensor(
        [
            utility(row["always"], row["answer"]) - utility(row["soft"], row["answer"])
            for row in rows
        ],
        dtype=x.dtype,
    )
    if (
        x.shape != (len(rows), 8)
        or not torch.isfinite(x).all()
        or len({r["reader"] for r in rows}) != 1
    ):
        raise ValueError("invalid gate calibration data")
    scales = x.std(dim=0, correction=0).clamp_min(1e-6)
    z = (x - x.mean(0)) / scales
    weights = (
        torch.linalg.solve(
            z.T @ z + 0.1 * len(x) * torch.eye(8, dtype=x.dtype), z.T @ (y - y.mean())
        )
        / scales
    )
    return {
        "schema": "antfly.gemmarilla.gain.v1",
        "head_sha256": head_hash,
        "reader_sha256": rows[0]["reader"],
        "weights": weights.tolist(),
        "intercept": float(y.mean() - x.mean(0) @ weights),
    }


def use_window(gate, row):
    if gate["reader_sha256"] != row["reader"]:
        raise ValueError("gate reader mismatch")
    return (
        gate["intercept"]
        + sum(a * b for a, b in zip(gate["weights"], row["features"], strict=True))
        > 0
    )


def supported(window, answer):
    """Byte boundaries mirror the native evidence-required short-answer mode."""

    def word(c):
        return c >= 128 or chr(c).isalnum() or c == 95

    def numeric(a, b, c):
        return b in b",.-" and 48 <= a <= 57 and 48 <= c <= 57

    text, phrase = window.encode(), answer.strip().encode()
    if not phrase:
        return False
    i = text.find(phrase)
    while i >= 0:
        j = i + len(phrase)
        if (
            not (i and word(text[i - 1]))
            and not (j < len(text) and word(text[j]))
            and not (i >= 2 and numeric(text[i - 2], text[i - 1], text[i]))
            and not (j + 1 < len(text) and numeric(text[j - 1], text[j], text[j + 1]))
        ):
            return True
        i = text.find(phrase, i + 1)
    return False


def decisions(row, gate):
    record = row["record"]
    answers = {k: row[k] for k in ("soft", "gated", "always")}
    if row["gated"] != row["always" if record["open"] else "soft"]:
        raise ValueError("gate mismatch")
    if gate is not None:
        answers["gain"] = row["always" if use_window(gate, row) else "soft"]
    answers["verbatim"] = (
        row["always"]
        if record["open"] and supported(record["window_text"], row["always"])
        else "UNKNOWN"
    )
    # Check the null preference as well as the threshold. Report the
    # permissive version above to measure the cost of this restriction.
    answers["required"] = answers["verbatim"] if record["margin"] > 0 else "UNKNOWN"
    return answers


def freeze(args):
    rows = read_rows(args.work / "second/gate.jsonl")
    used = {
        r["name"]
        for split in ["train", "calibration"]
        for r in read_rows(args.work / "cache" / split / "index.jsonl")
    }
    if used.intersection(r["name"] for r in rows) or len(
        {r["name"] for r in rows}
    ) != len(rows):
        raise ValueError("gate fitting data overlaps span training or calibration")
    reserved = args.work / "gate.jsonl"
    manifest = json.loads((args.work / "cache/train/cache.json").read_text())
    if manifest["reserve_sha256"] != g.digest(reserved) or [
        r["name"] for r in rows
    ] != [r["name"] for r in read_rows(reserved)]:
        raise ValueError("gate fitting data differs from reserved rows")
    path = args.head / "gain.json"
    gate = fit_gain(rows, g.digest(args.head / "span-head.safetensors"))
    with path.open("x") as f:
        json.dump(gate, f, indent=2)
    print("frozen", g.digest(path), flush=True)


def overlap_filter(args):
    """Exclude question text seen in either head's data, gate fit or development."""

    def key(row):
        return " ".join(row["question"].casefold().split())

    seen = {
        key(r)
        for split in ("dev", "gate", "dispatch")
        for r in read_rows(args.work / f"{split}.jsonl")
    }
    used = {
        r["name"]
        for cache in [args.previous, args.work / "cache"]
        for split in ("train", "calibration")
        for r in read_rows(cache / split / "index.jsonl")
    }
    for task in (*TASKS, "coqa"):
        seen.update(
            key(r)
            for r in read_rows(args.examples / f"{task}.jsonl")
            if r["name"] in used
        )
    return {
        r["name"]
        for r in read_rows(args.work / "validation.jsonl")
        if key(r) not in seen
    }


def paired_interval(diff):
    """Percentile interval of paired changes on a 0–100 scale."""
    import numpy as np

    rng = np.random.default_rng(23)
    x = np.array(diff, dtype=float)
    draws = rng.choice(x, size=(10000, len(x))).mean(axis=1)
    return np.percentile(draws * 100, [2.5, 97.5]).tolist()


def metrics(rows, gate=None, *, literal=False, intervals=False):
    answers = [decisions(r, gate) for r in rows]

    def score(pred, ref):
        return float(pred == ref) if literal else gsm.exact_match(pred, ref)

    result = {}
    for arm in answers[0]:
        preds = [a[arm] for a in answers]
        scores = [score(p, r["answer"]) for p, r in zip(preds, rows, strict=True)]
        diffs = [
            s - score(r["soft"], r["answer"]) for s, r in zip(scores, rows, strict=True)
        ]
        n = len(rows)
        stat = {
            "n": n,
            "correct": int(sum(scores)),
            "em": 100 * sum(scores) / n,
            "f1": 100
            * sum(
                gsm.token_f1(p, r["answer"]) for p, r in zip(preds, rows, strict=True)
            )
            / n,
            "unknown": preds.count("UNKNOWN"),
            "wins": diffs.count(1),
            "losses": diffs.count(-1),
        }
        if intervals and arm != "soft":
            stat["delta_ci"] = paired_interval(diffs)
        result[arm] = stat
    result["gated"]["opened"] = sum(r["record"]["open"] for r in rows)
    result["required"]["opened"] = sum(
        r["record"]["open"] and r["record"]["margin"] > 0 for r in rows
    )
    if gate is not None:
        result["gain"]["opened"] = sum(use_window(gate, r) for r in rows)
    return result


def unambiguous(rows):
    """DROP validation flattens multiple annotators and answer spans into one string.

    Collapse exact repeated answers only. Exclude ambiguous lists from this
    diagnostic and preserve every original row in the raw score.
    """
    for row in rows:
        if row["source"] != "drop":
            yield row
            continue
        parts = row["answer"].split(", ")
        if len(set(parts)) == 1 and parts[0].strip():
            yield {**row, "answer": parts[0]}


def report(args):
    import numpy as np

    gate = json.loads((args.work / "dual/gain.json").read_text())
    if gate["head_sha256"] != g.digest(args.work / "dual/span-head.safetensors"):
        raise ValueError("gate head mismatch")
    clean = overlap_filter(args)
    out = {}
    matrix = {}
    for run in ("first", "second"):
        active = gate if run == "second" else None
        out[run] = {}
        for split in ("validation", "challenge"):
            cases = read_rows(args.work / f"{split}.jsonl")
            rows = read_rows(args.work / run / f"{split}.jsonl")
            if len({r["name"] for r in rows}) != len(rows):
                raise ValueError("duplicate predictions")
            for c, r in zip(cases, rows, strict=True):
                for k in ("name", "source", "answer"):
                    if c[k] != r[k]:
                        raise ValueError("unmatched case")
                record = r["record"]
                if record["window_text"] not in c["documents"][record["document"]]:
                    raise ValueError("unknown excerpt")
            if run == "second":
                baseline = read_rows(args.work / "first" / f"{split}.jsonl")
                for left, right in zip(baseline, rows, strict=True):
                    if any(
                        left[k] != right[k]
                        for k in ("name", "soft", "soft_stop", "reader")
                    ):
                        raise ValueError("unmatched pooled baseline")
            if split == "validation":
                scores = {
                    key: metrics(
                        [r for r in rows if r["source"] == key], active, intervals=True
                    )
                    for key in TASKS
                }
                scores["overall"] = metrics(rows, active, intervals=True)
                filtered = list(unambiguous(rows))
                scores["drop_consensus"] = metrics(
                    [r for r in filtered if r["source"] == "drop"],
                    active,
                    intervals=True,
                )
                scores["short_answers"] = metrics(filtered, active, intervals=True)
                scores["unseen_short_answers"] = metrics(
                    [r for r in filtered if r["name"] in clean], active, intervals=True
                )
                scores["unseen_questions"] = metrics(
                    [r for r in rows if r["name"] in clean], active, intervals=True
                )
                scores["short_answers_with_digits"] = metrics(
                    [r for r in filtered if any(c.isdigit() for c in r["answer"])],
                    active,
                )
                for arm in scores["overall"]:
                    matrix[run + "-" + arm] = np.array(
                        [
                            gsm.exact_match(decisions(r, active)[arm], r["answer"])
                            for r in rows
                        ]
                    )
            else:
                scores = {}
                for field in (
                    "missing",
                    "present",
                    *sorted({c["field"] for c in cases}),
                ):
                    selected = [
                        r
                        for r, c in zip(rows, cases, strict=True)
                        if (field == "missing" and c["kind"] == "negative")
                        or (
                            field in ("present", c["field"]) and c["kind"] == "positive"
                        )
                    ]
                    scores[field] = metrics(selected, active, literal=True)
            out[run][split] = scores
    pairs = [
        ("second-gain", "second-always"),
        ("second-gain", "second-gated"),
        ("second-always", "first-always"),
        ("second-gated", "first-gated"),
        ("second-gain", "first-gated"),
        ("second-required", "second-verbatim"),
    ]
    out["comparisons"] = {}
    for a, b in pairs:
        diff = matrix[a] - matrix[b]
        out["comparisons"][a + " vs " + b] = {
            "delta": float(100 * diff.mean()),
            "ci": paired_interval(diff),
        }
    text = json.dumps(out, indent=2)
    (args.work / "report.json").write_text(text + "\n")
    print(text)


def controls(args):
    """Test gate acceptance on rotated collections without generating answers."""
    cases, vectors = load_inputs(args.work, "dev")
    wrong, inputs = [], []
    for task in ("triviaqa", "squad_v2"):
        indices = [i for i, c in enumerate(cases) if c["source"] == task]
        for i, j in zip(indices, indices[1:] + indices[:1], strict=True):
            question, other = cases[i], cases[j]
            if any(
                question["answer"].casefold() in d.casefold()
                for d in other["documents"]
            ):
                continue
            wrong.append(
                {
                    **question,
                    "documents": other["documents"],
                    "wrong_name": other["name"],
                }
            )
            inputs.append(torch.cat([vectors[i][:1], vectors[j][1:]]))
    for run, head in (("first", args.first), ("second", args.work / "dual")):
        original = {
            r["name"]: r["record"] for r in read_rows(args.work / run / "dev.jsonl")
        }
        pairs = [
            {
                "name": c["name"],
                "other": c["wrong_name"],
                "original": original[c["name"]],
                "wrong": r,
            }
            for c, r in zip(
                wrong, g.predict(args.encoder, head, wrong, inputs), strict=True
            )
        ]
        write_rows(args.work / run / "control.jsonl", pairs)
        for k in ("original", "wrong"):
            print(
                run,
                k,
                "pairs",
                len(pairs),
                "open",
                sum(p[k]["open"] for p in pairs),
                "strict",
                sum(p[k]["open"] and p[k]["margin"] > 0 for p in pairs),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, keys in [
        ("prepare", ("work", "encoder", "data", "examples", "previous")),
        ("evaluate", ("work", "encoder", "decoder", "reader", "first")),
        ("controls", ("work", "encoder", "first")),
        ("report", ("work", "examples", "previous")),
    ]:
        p = commands.add_parser(name)
        for key in keys:
            p.add_argument("--" + key, required=True, type=Path)
        if name == "prepare":
            p.add_argument("--seed", type=int, default=316)
        if name == "evaluate":
            p.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
        reserve(args)
        extra_inputs(args)
    elif args.command == "evaluate":
        if args.batch <= 0:
            parser.error("batch size must be positive")
        args.run, args.head, args.splits = (
            "first",
            args.first,
            ["dev", "challenge", "validation"],
        )
        decoder = evaluate(args)
        args.run, args.head, args.splits = (
            "second",
            args.work / "dual",
            ["gate", "dev", "challenge", "validation"],
        )
        evaluate(args, decoder)
    elif args.command == "controls":
        controls(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
