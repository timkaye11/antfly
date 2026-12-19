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

"""Train and audit the optional Gemmarilla answer verifier on frozen proposals."""

import argparse
import hashlib
import json
import math
import random
import re
import shutil
from pathlib import Path

import gemma_copy_study as study
import gemma_span_copy as copy
import gemma_vector_store as store
import qwen_span_copy as span
import torch

SCHEMA = "antfly.gemmarilla.evidence.v1"


def groups(seed, n, *, held=False):
    """Each group holds the facts fixed and varies the requested entity and role."""
    rng = random.Random(seed)
    roles = (
        (("archivist", "illustrator"), ("designer", "curator"), ("producer", "editor"))
        if held
        else (
            ("manager", "auditor"),
            ("pilot", "engineer"),
            ("author", "translator"),
            ("captain", "coach"),
        )
    )
    used = set()

    def name():
        while True:
            word = "".join(
                rng.choice("bcdfghjklmnpqrstvwxyz") + rng.choice("aeiou")
                for _ in range(3)
            ).title()
            if word not in used:
                used.add(word)
                return word

    for i in range(n):
        first, second, absent = name(), name(), name()
        one, two = rng.choice(roles)
        a, b, c, d = (name() for _ in range(4))
        place = i % 3 == 0
        if place:
            one, two = (
                ("symposium", "exhibition")
                if held
                else rng.choice(
                    [
                        ("seminar", "conference"),
                        ("concert", "festival"),
                        ("meeting", "workshop"),
                    ]
                )
            )
            a, b, c, d = rng.sample(
                (
                    "Vienna",
                    "Dublin",
                    "Riga",
                    "Madrid",
                    "Florence",
                    "Prague",
                    "Naples",
                    "Oslo",
                )
                if held
                else (
                    "London",
                    "Sydney",
                    "Dakar",
                    "Tokyo",
                    "Lima",
                    "Milan",
                    "Boston",
                    "Paris",
                ),
                4,
            )
        if i % 3 == 2:
            one, two = (
                ("catalog number", "order number")
                if held
                else rng.choice(
                    [
                        ("ticket number", "batch number"),
                        ("access code", "reference code"),
                        ("tracking number", "receipt number"),
                    ]
                )
            )
            a, b, c, d = (
                f"{rng.choice('ABC')}{x}" for x in rng.sample(range(1000, 9999), 4)
            )

        def sentence(site, role, value, place=place):
            if place:
                return (
                    f"The {site} {role} took place in {value}."
                    if held
                    else f"{value} hosted the {site} {role}."
                )
            if held:
                return f"{site} lists {value} as its {role}."
            return rng.choice(
                [
                    f"The {role} for {site} is {value}.",
                    f"{site} has {value} as its {role}.",
                ]
            )

        def ask(site, role, place=place):
            if place:
                return (
                    f"Which city hosted the {site} {role}?"
                    if held
                    else f"Where was the {site} {role} held?"
                )
            return (
                f"Give the {role} for {site}."
                if held
                else rng.choice(
                    [
                        f"What is the {role} for {site}?",
                        f"For {site}, what is the {role}?",
                    ]
                )
            )

        x, y, z, _ = (
            sentence(first, one, a),
            sentence(first, two, b),
            sentence(second, one, c),
            sentence(second, two, d),
        )
        for kind, site, role, docs, gold in [
            ("entity", first, one, [x, z], a),
            ("swap", second, one, [x, z], c),
            ("role", first, two, [x, y], b),
            (
                "together",
                first,
                one,
                [x + " " + z if rng.randrange(2) else z + " " + x],
                a,
            ),
            ("absent", absent, one, [x, z], None),
            ("missing_role", first, two, [x, z], None),
            ("crossed", first, one, [y, z], None),
            ("joined_cross", second, two, [z + " " + y], None),
            ("conflict", first, one, [x, sentence(first, one, d)], None),
        ]:
            rng.shuffle(docs)
            yield {
                "name": f"pairs-{seed}-{i}-{kind}",
                "source": kind,
                "question": ask(site, role),
                "documents": docs,
                "answer": gold,
            }


def rotated(cases, xs):
    """Hold the query fixed and rotate collections within each task and split."""
    for source in sorted({r["source"] for r in cases}):
        idx = [i for i, c in enumerate(cases) if c["source"] == source]
        for i, j in zip(idx, idx[1:] + idx[:1], strict=True):
            case, other = cases[i], cases[j]
            docs = other["documents"]
            if (
                i == j
                or docs == case["documents"]
                or any(case["answer"].casefold() in d.casefold() for d in docs)
            ):
                continue
            yield (
                {
                    "name": "rotated-" + case["name"],
                    "source": "rotated",
                    "question": case["question"],
                    "documents": docs,
                    "answer": None,
                },
                torch.cat([xs[i][:1], xs[j][1:]]),
            )


def corpus(args):
    model = store.OfficialEmbedder.load(args.encoder, device="cuda")
    for split, seed, n in [
        ("fit", 341, 400),
        ("cal", 342, 100),
        ("fresh", 417, 100),
        ("check", 9417, 100),
    ]:
        cases = list(groups(seed, n, held=split in ("fresh", "check")))
        xs = study.pool(model, cases)
        print(split, len(cases), flush=True)
        yield split, cases, xs
    dispatch = study.read_rows(args.study / "dispatch.jsonl")
    for c in dispatch:
        if c["answer"] == "UNKNOWN":
            c["answer"] = None
    yield "dispatch", dispatch, study.pool(model, dispatch)
    del model
    cases, xs = study.load_inputs(args.study, "gate")
    # A whole prepared passage collection stays on one side of calibration.

    def is_cal(c):
        return (
            int.from_bytes(
                hashlib.sha256(json.dumps(sorted(c["documents"])).encode()).digest()[
                    :4
                ],
                "little",
            )
            % 5
            == 0
        )

    for split, flag in [("train_qa", False), ("cal_qa", True)]:
        subset = [(c, x) for c, x in zip(cases, xs, strict=True) if is_cal(c) == flag]
        yield split, *zip(*subset, strict=True)
    for split in ("challenge", "validation"):
        yield split, *study.load_inputs(args.study, split)


def candidates(s, e, lo, hi, limit):
    """Raw top-k positions in one document. Stable ties match best_span."""
    if limit == 1:
        yield span.best_span(s, e, [(lo, hi)], copy.MAX_SPAN)
        return
    if limit < 1 or lo < 0 or not lo < hi < len(s) or s.shape != e.shape:
        raise ValueError("invalid proposal bounds")
    start = s[lo + 1 : hi + 1].float()
    end = e[lo + 1 : hi + 1].float()
    scores = start[:, None] + end[None, :]
    mask = torch.ones_like(scores, dtype=torch.bool).triu().tril(copy.MAX_SPAN - 1)
    raw = scores.masked_fill(~mask, -torch.inf).flatten()
    null = float(s[0] + e[0])
    for idx in raw.argsort(descending=True, stable=True)[:limit].tolist():
        a, b = divmod(idx, len(start))
        if a > b or b - a >= copy.MAX_SPAN:
            break
        yield lo + a, lo + b, float(raw[idx]), null


@torch.inference_mode()
def propose(tok, model, head, cases, xs, *, capture=None, top_k=1):
    """Produce up to top_k in-document candidates per retrieved passage with a shared null."""
    layouts = []
    rankings = []
    for c, x in zip(cases, xs, strict=True):
        scores = x[1:].double() @ x[0].double()
        top = scores.argsort(descending=True, stable=True).tolist()[:2]
        docs = [tok.encode(c["documents"][i]) for i in top]
        if any(not doc or len(doc) > 512 for doc in docs):
            raise ValueError("invalid length")
        rankings.append([(i, float(scores[i])) for i in top])
        layouts.append((copy.prefix(tok, c["question"]), docs))
    encoded = copy.features(model, tok, layouts, 48, dual=True)
    bounds = [span.doc_bounds(list(map(len, docs))) for _, docs in layouts]
    features = encoded.split([b[-1][1] for b in bounds])
    start, end, _ = head(*(v.cuda() for v in span.pad_batch(features, bounds)))
    for case, ranking, (_, docs), limits, s, e, states in zip(
        cases, rankings, layouts, bounds, start.cpu(), end.cpu(), features, strict=True
    ):
        proposals = []
        for (idx, similarity), doc, (lo, hi) in zip(ranking, docs, limits, strict=True):
            for rank, (begin, finish, score, null) in enumerate(
                candidates(s, e, lo, hi, top_k), 1
            ):
                if rank == 1:
                    peak = score
                a, b = begin - lo, finish - lo + 1
                text = case["documents"][idx]
                before = tok.decode(doc[:a])
                literal = tok.decode(doc[a:b])
                answer = literal.strip(" \t\r\n")
                if not answer or not text.startswith(before + literal):
                    continue
                offset = len((before + literal[: literal.index(answer)]).encode())
                proposals.append(
                    {
                        "doc": idx,
                        "similarity": similarity,
                        "margin": score - null,
                        "answer": answer,
                        "offset": offset,
                        "start": a,
                        "end": b,
                    }
                )
                if top_k > 1:
                    proposals[-1].update(rank=rank, gap=peak - score)
                if capture is not None:
                    capture(
                        proposals[-1],
                        states[lo:hi],
                        s[lo + 1 : hi + 1],
                        e[lo + 1 : hi + 1],
                    )
        yield proposals


@torch.inference_mode()
def collect(args):
    args.work.mkdir(exist_ok=False, parents=True)
    source = args.study / "dual"
    if json.loads((source / "span.json").read_text())["schema"] != copy.DUAL:
        raise ValueError("need a dual-layer head")
    head, _ = copy.load_head(source, args.encoder)
    digest = copy.digest(source / "span-head.safetensors")
    head.cuda()
    tok = copy.tokenizer(args.encoder)
    model = copy.encoder(args.encoder)
    torch.backends.cuda.matmul.allow_tf32 = False
    for split, cases, xs in corpus(args):
        examples = list(zip(cases, xs, strict=True))
        if split in ("train_qa", "cal_qa", "validation"):
            examples.extend(rotated(cases, xs))
        rows = []
        for i in range(0, len(examples), 48):
            chunk = examples[i : i + 48]
            for (c, x), options in zip(
                chunk, propose(tok, model, head, *zip(*chunk, strict=True)), strict=True
            ):
                rows.append({**c, "proposals": options})
            if i % 480 == 0:
                print(split, len(rows), "/", len(examples), flush=True)
        study.write_rows(args.work / f"{split}.jsonl", rows)
        print("done", split, len(rows), flush=True)

    freeze_proposals(args.work, digest)


def freeze_proposals(work, digest):
    manifest = {
        "head_sha256": digest,
        "files": {p.stem: copy.digest(p) for p in sorted(work.glob("*.jsonl"))},
    }
    with (work / "proposals.json").open("x") as f:
        json.dump(manifest, f, indent=2)


# UTF-8 byte offsets and ASCII folding keep the Python and Zig routines identical.
WORD = re.compile(rb"[A-Za-z0-9_\x80-\xff]+")
IGNORE = set(
    b"who what when which how where why the for was were did does has have and from are that this give its with held hosted city number".split()
)
SEPARATORS = re.compile(rb"[.!?;\n]")


def whole(doc, start, end):
    def joined(i):
        return (
            0 < i < len(doc) - 1
            and doc[i] in b",.-"
            and doc[i - 1 : i].isdigit()
            and doc[i + 1 : i + 2].isdigit()
        )

    return (
        0 <= start < end <= len(doc)
        and not (start and WORD.match(doc, start - 1))
        and not WORD.match(doc, end)
        and not joined(start - 1)
        and not joined(end)
    )


def support_features(question, document, p):
    """Use question coverage over the full document and the answer sentence."""
    doc = document.encode()
    ans = p["answer"].encode()
    start = p["offset"]
    end = start + len(ans)
    if doc[start:end] != ans:
        raise ValueError("candidate source mismatch")
    a = max(doc.rfind(bytes([c]), 0, start) for c in b".!?;\n") + 1
    stop = SEPARATORS.search(doc, end)
    sent = doc[a : stop.start() if stop else len(doc)]
    words = set(WORD.findall(doc.lower()))
    local = set(WORD.findall(sent.lower()))
    answer = set(WORD.findall(ans.lower()))
    terms = []
    names = []
    for i, w in enumerate(WORD.findall(question.encode())):
        entity = bool(re.search(rb"[0-9]", w)) or (i > 0 and w[:1].isupper())
        if entity:
            names.append(w.lower())
        elif len(w) < 3 or w.lower() in IGNORE:
            continue
        terms.append(w.lower())

    def coverage(query, source, default=0):
        return sum(w in source for w in query) / len(query) if query else default

    return [
        max(-16, min(16, p["margin"])),
        p["similarity"],
        coverage(terms, words),
        coverage(terms, local),
        coverage(names, words, 1),
        coverage(names, local, 1),
        int(any(w not in words for w in names)),
        int(bool(terms) and all(w in local for w in terms)),
        coverage(terms, answer),
    ]


def valid(row, p):
    start = p["offset"]
    doc = row["documents"][p["doc"]].encode()
    return whole(doc, start, start + len(p["answer"].encode()))


def correct(row, value):
    if row["answer"] is None or value is None:
        return False
    if row["source"] in study.TASKS:
        return bool(study.gsm.exact_match(value, row["answer"]))
    return row["answer"] == value


def features(row, p):
    return support_features(row["question"], row["documents"][p["doc"]], p)


def train(families, head_hash):
    """L2-regularized logistic regression with equal weight per family and outcome."""
    xs, ys, ws = [], [], []
    for rows in families:
        begin = len(xs)
        for row in rows:
            # Conflict is a property of the pair. Neither document alone resolves it.
            if row["source"] == "conflict":
                continue
            for p in row["proposals"]:
                if valid(row, p):
                    xs.append(features(row, p))
                    ys.append(int(correct(row, p["answer"])))
        n = len(xs) - begin
        if not n:
            raise ValueError("empty training family")
        npos = sum(ys[begin:])
        if 0 < npos < n:
            ws.extend(
                0.5 / len(families) / (npos if positive else n - npos)
                for positive in ys[begin:]
            )
        else:
            ws.extend([1 / n / len(families)] * n)
    if set(ys) != {0, 1}:
        raise ValueError("need both outcomes")
    x, y, w = (torch.tensor(v, dtype=torch.float64) for v in (xs, ys, ws))
    if not torch.isfinite(x).all():
        raise ValueError("invalid features")
    center = (w[:, None] * x).sum(0)
    scale = ((x - center).square() * w[:, None]).sum(0).sqrt().clamp_min(1e-6)
    z = (x - center) / scale
    beta = torch.zeros(x.size(1) + 1, dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS(
        [beta], line_search_fn="strong_wolfe", max_iter=100, tolerance_change=1e-12
    )

    def coefficients():
        # Additional document or local matches must never count against a candidate.
        positive = torch.nn.functional.softplus
        return torch.cat(
            [
                positive(beta[:6]),
                -positive(beta[6:7]),
                positive(beta[7:8]),
                -positive(beta[8:9]),
            ]
        )

    def loss():
        opt.zero_grad()
        logits = z @ coefficients() + beta[-1]
        cost = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits, y, weight=w, reduction="sum"
            )
            + 0.001 * coefficients().square().sum()
        )
        cost.backward()
        return cost

    opt.step(loss)
    weights = coefficients().detach() / scale
    return {
        "schema": SCHEMA,
        "head_sha256": head_hash,
        "weights": weights.tolist(),
        "intercept": float(beta[-1].detach() - center @ weights),
    }


def rank(row, model):
    scored = []
    for p in row["proposals"]:
        if valid(row, p):
            score = model["intercept"] + sum(
                a * b for a, b in zip(model["weights"], features(row, p), strict=True)
            )
            if not math.isfinite(score):
                raise ValueError("nonfinite verifier score")
            scored.append({**p, "score": score})
    return sorted(scored, key=lambda p: -p["score"])


def select(ranked, threshold):
    if not ranked:
        return None, "fragment"
    if ranked[0]["score"] < threshold:
        return None, "insufficient"
    if (
        len(ranked) > 1
        and ranked[1]["score"] >= threshold
        and ranked[0]["answer"].encode().lower() != ranked[1]["answer"].encode().lower()
    ):
        return None, "conflict"
    return ranked[0], "supported"


def calibrate(families, model):
    """Reward a correct answer by 1, penalize a wrong answer by 0.2, and cap negative acceptance at 5% per family."""
    prepared = []
    for rows in families:
        ranked = [(r, rank(r, model)) for r in rows]
        if not any(r["answer"] is None for r in rows) or not any(
            r["answer"] is not None for r in rows
        ):
            raise ValueError("missing calibration negatives")
        prepared.append(ranked)
    scores = []
    for step in range(-40, 81):
        threshold = step / 10
        family_stats = []
        for pairs in prepared:
            hits = errors = false = negatives = 0
            for row, options in pairs:
                choice, _ = select(options, threshold)
                negatives += row["answer"] is None
                if choice:
                    hit = correct(row, choice["answer"])
                    hits += hit
                    errors += not hit
                    false += row["answer"] is None
            family_stats.append(
                {
                    "utility": (hits - 0.20 * errors) / (len(pairs) - negatives),
                    "negative_acceptance": false / negatives,
                    "hits": hits,
                    "errors": errors,
                    "negatives": negatives,
                }
            )
        if all(s["negative_acceptance"] <= 0.05 for s in family_stats):
            scores.append(
                (sum(s["utility"] for s in family_stats), threshold, family_stats)
            )
    if not scores:
        raise ValueError("negative acceptance target missed")
    _, threshold, stats = max(scores)
    return threshold, stats


def load_rows(args, name):
    manifest = json.loads((args.work / "proposals.json").read_text())
    path = args.work / (name + ".jsonl")
    if manifest["head_sha256"] != copy.digest(
        args.study / "dual/span-head.safetensors"
    ) or manifest["files"][name] != copy.digest(path):
        raise ValueError("stale proposals")
    rows = study.read_rows(path)
    if len({r["name"] for r in rows}) != len(rows):
        raise ValueError("duplicate proposal row")
    return rows


def fit(args):
    source = args.study / "dual"
    digest = copy.digest(source / "span-head.safetensors")
    if json.loads((source / "span.json").read_text())["weights_sha256"] != digest:
        raise ValueError("head mismatch")
    train_rows = [load_rows(args, key) for key in ("fit", "train_qa", "dispatch")]
    dispatch = train_rows[-1]
    train_rows[-1] = dispatch[:2560]
    keyed = load_rows(args, "cal")
    cal_rows = [load_rows(args, "cal_qa"), dispatch[2560:]]
    if args.profile == "strict":
        cal_rows.append(keyed)
    else:
        # Isolate entity swaps. This calibration deliberately excludes the
        # harder wrong-role and contradictory-document cases.
        cal_rows.append(
            [r for r in keyed if r["source"] in ("entity", "swap", "absent")]
        )

    def ids(groups):
        return {row["name"] for rows in groups for row in rows}

    if ids(train_rows) & ids(cal_rows):
        raise ValueError("calibration overlap")
    model = train(train_rows, digest)
    model["threshold"], stats = calibrate(cal_rows, model)
    args.output.mkdir(exist_ok=False, parents=True)
    for name in ["span-head.safetensors", "span.json"]:
        shutil.copyfile(source / name, args.output / name)
    (args.output / "verifier.json").write_text(
        json.dumps(model, indent=2, allow_nan=False) + "\n"
    )
    (args.output / "calibration.json").write_text(
        json.dumps({"profile": args.profile, "statistics": stats}, indent=2) + "\n"
    )
    print("calibration", stats)
    print(model)


def short_answer(best, reason):
    """Final guard for copy spans bridging two facts. Keep threshold fitting fixed."""
    if best and re.search(r"[\r\n]|[.!?;][ \t]", best["answer"]):
        return None, "multiple_sentences"
    return best, reason


def compare(row, model, decoder=None):
    """All extractive modes see exactly the same proposed spans and logits."""
    raw = max(row["proposals"], key=lambda p: p["margin"], default=None)
    by_margin = raw["answer"] if raw and raw["margin"] > 0 else None
    ranked = rank(row, model)
    best, reason = select(ranked, model["threshold"])
    selected, reason = short_answer(best, reason)
    values = {
        "margin": by_margin,
        "rerank": ranked[0]["answer"] if ranked else None,
        "before_boundary": best["answer"] if best else None,
        "verified": selected["answer"] if selected else None,
    }
    if decoder is not None:
        if decoder["name"] != row["name"]:
            raise ValueError("wrong decoder row")
        value = study.decisions(decoder, None)["required"]
        values["required"] = None if value == "UNKNOWN" else value
    return {
        "name": row["name"],
        "source": row["source"],
        "answer": row["answer"],
        "verified_document": selected["doc"] if selected else None,
        "reason": reason,
        "predictions": values,
        "ranked": ranked,
    }


def summarize(rows):
    out = {}
    for mode in rows[0]["predictions"]:
        answered = hits = 0
        for row in rows:
            value = row["predictions"][mode]
            answered += value is not None
            hits += correct(row, value)
        out[mode] = {
            "total": len(rows),
            "correct": hits,
            "wrong": answered - hits,
            "unknown": len(rows) - answered,
            "precision": hits / answered if answered else None,
        }
    return out


def load_verifier(directory, study_path):
    model = json.loads((directory / "verifier.json").read_text())
    if (
        model["schema"] != SCHEMA
        or model["head_sha256"]
        != copy.digest(study_path / "dual/span-head.safetensors")
        or model["head_sha256"] != copy.digest(directory / "span-head.safetensors")
    ):
        raise ValueError("stale verifier")
    if len(model["weights"]) != 9 or not all(
        math.isfinite(x)
        for x in [model["intercept"], model["threshold"], *model["weights"]]
    ):
        raise ValueError("invalid verifier")
    return model


def evaluate(args):
    model = load_verifier(args.output, args.study)
    result = {}
    for name in ("fresh", "check", "challenge", "validation"):
        rows = load_rows(args, name)
        decoders = (
            {}
            if name in ("fresh", "check")
            else {
                r["name"]: r
                for r in study.read_rows(args.study / "second" / (name + ".jsonl"))
            }
        )
        if name == "validation":
            # Keep the identical DROP filtering used in the preceding copy study.
            rows = list(study.unambiguous(rows))
        records = []
        for c in rows:
            if c["answer"] == "UNKNOWN":
                c["answer"] = None
            decoder = (
                decoders[c["name"]]
                if name not in ("fresh", "check") and c["source"] != "rotated"
                else None
            )
            records.append(compare(c, model, decoder))
        study.write_rows(
            args.output.parent / (args.output.name + "-" + name + "-answers.jsonl"),
            records,
        )
        summary = {}
        for field in ["present", "missing", *sorted({r["source"] for r in records})]:
            selected = [
                r
                for r in records
                if (field == "present" and r["answer"] is not None)
                or (field == "missing" and r["answer"] is None)
                or r["source"] == field
            ]
            if selected:
                summary[field] = summarize(selected)
        result[name] = summary
    (args.output.parent / (args.output.name + "-metrics.json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


def demo(args):
    """Export only synthetic text and recorded answers from the two audited profiles."""
    rows = list(groups(417, 100, held=True))
    examples = []
    profiles = {}
    for profile in ("strict", "entity"):
        directory = args.results / profile
        calibration = json.loads((directory / "calibration.json").read_text())
        model = load_verifier(directory, args.study)
        if calibration["profile"] != profile:
            raise ValueError("unexpected profile")
        profiles[profile] = model
    if {k: v for k, v in profiles["strict"].items() if k != "threshold"} != {
        k: v for k, v in profiles["entity"].items() if k != "threshold"
    }:
        raise ValueError("different verifier models")
    data = load_rows(args, "fresh")
    for i in (45, 2, 4, 6, 8, 25, 152):
        row = rows[i]
        if any(data[i][k] != value for k, value in row.items()):
            raise ValueError("unexpected synthetic example")
        answers = {key: compare(data[i], model) for key, model in profiles.items()}
        examples.append(
            {
                **row,
                "raw": answers["strict"]["predictions"]["margin"],
                "scores": [
                    {"doc": p["doc"], "score": p["score"]}
                    for p in answers["strict"]["ranked"]
                ],
                "profiles": {
                    key: {
                        "answer": resp["predictions"]["verified"],
                        "reason": resp["reason"],
                    }
                    for key, resp in answers.items()
                },
            }
        )
    args.output.write_text(
        json.dumps(
            {
                "head_sha256": profiles["strict"]["head_sha256"],
                "thresholds": {
                    key: model["threshold"] for key, model in profiles.items()
                },
                "cases": examples,
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for cmd in ("collect", "fit", "evaluate", "demo"):
        p = sub.add_parser(cmd)
        p.add_argument(
            "--study",
            type=Path,
            required=True,
            help="completed dual-layer study directory",
        )
        p.add_argument(
            "--work",
            type=Path,
            required=True,
            help="new frozen proposal directory for collect, existing directory otherwise",
        )
        if cmd == "demo":
            p.add_argument("--results", type=Path, required=True)
        if cmd == "fit":
            p.add_argument("--profile", choices=("strict", "entity"), default="strict")
        p.add_argument(
            "--encoder" if cmd == "collect" else "--output", type=Path, required=True
        )
    args = parser.parse_args()
    {"collect": collect, "fit": fit, "evaluate": evaluate, "demo": demo}[args.action](
        args
    )


if __name__ == "__main__":
    main()
