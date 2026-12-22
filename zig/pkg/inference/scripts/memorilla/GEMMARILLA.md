# Gemmarilla in Antfly's native inference runtime

This offline Zig runner shares the learned-slot pipeline with Memorilla and the [browser playground](../../web/memory/README.md). It accepts the four hash-pinned FP32 Gemmarilla readers. The loader splits the packed PyTorch attention weights along the output axis, including the biases. It keeps the existing Qwen server profile and artifact checks separate.

Build from the repository root with Zig 0.17.0.

```sh
(cd zig && ZIG_GLOBAL_CACHE_DIR="$PWD/.zig-cache/global" zig build inference-gemmarilla -Doptimize=ReleaseFast -Dcuda=false -Dmetal=false)
RUN=zig/zig-out/bin/antfly-gemmarilla
```

## Ask a question

Set `GEMMARILLA` to a local snapshot of [antflydb/Gemmarilla-E4B](https://huggingface.co/antflydb/Gemmarilla-E4B). Use the matching HF SafeTensors directories for `ENCODER` (google/embeddinggemma-2) and `DECODER` (google/gemma-4-E4B-it). The snapshot's config pins the base model and tokenizer hashes. Verify those separately. The command checks reader bytes and architecture compatibility, and loads the base models from local disk.

```sh
"$RUN" "$GEMMARILLA/model.safetensors" --ask "$ENCODER" "$DECODER" \
  "$GEMMARILLA/prompts.json" triviaqa \
  "Which city hosted the annual research retreat?" \
  "The annual research retreat was hosted in Tokyo, Japan. The researchers gathered in Tokyo for a week of workshops."
```

Pass one question followed by one or more quoted chunks. The result is a JSON object with the reader name, prompt IDs, generated IDs and answer. Loading the full decoder from cold storage can take minutes. Use the persistent session below to amortize startup. The input limit is 4,096 documents with 8,192 framed encoder tokens each. Use smaller collections to fit your memory budget.

The encoder uses SentencePiece with BOS/EOS, the retrieval prefixes and 768-dimensional normalized vectors rounded through FP16. Gemma gets the task system prompt and suffix, with 16 consecutive image placeholders inside the memory delimiters. The prefill replaces those rows after embedding scaling, uses pad ID 0 for their per-layer token identities and runs greedy paged decoding until a stop token or the task budget. Different floating-point kernels can change the generated answer.

Select weights explicitly. The published comparison used `variants/qa/model.safetensors` for TriviaQA and NarrativeQA, the respective `variants/pv4` and `variants/pmv2` files for personalization, and the general reader for the other tasks. The example above uses the general reader, like the browser.

## Persistent sessions and CUDA

Build with CUDA enabled on the Spark. The default execution path stays on CPU until you pass `--cuda`. This option requires CUDA and propagates load errors. It works with one-shot calls, precomputed vectors, and the local JSONL interface.

```sh
(cd zig && ZIG_GLOBAL_CACHE_DIR="$PWD/.zig-cache/global" zig build inference-gemmarilla -Doptimize=ReleaseSmall -Dcuda=true -Dmetal=false)
RUN=zig/zig-out/bin/antfly-gemmarilla
"$RUN" --cuda --serve "$GEMMARILLA/model.safetensors" --ask-copy \
  "$ENCODER" "$STUDY/dual" "$DECODER" "$GEMMARILLA/prompts.json" triviaqa <<'JSONL'
{"question":"Which city hosted the annual research retreat?","documents":["The trustees held their annual budget meeting in Rome, Italy.","The annual research retreat took place in Berlin. The group spent a week in Berlin."]}
{"question":"Which city hosted the annual research retreat?","documents":["The trustees held their annual budget meeting in Rome, Italy.","The annual research retreat took place in Lisbon. The group spent a week in Lisbon."]}
JSONL
```

Use `--serve` before the normal command and omit the question and documents on the command line. Send one UTF-8 JSON object per line with a string `question` and a nonempty array of string `documents`. Keep each line under 4 MiB. Responses are ordered, one JSON object per line. A malformed request returns an `error` field. An oversized line terminates the stream. Close stdin to release the weights. This is a local sequential process with no network listener. Each request builds fresh evidence, prompt, and KV state. Only the models, tokenizers and task configuration persist. A session uses one task, one policy and one reader.

For pooled generation use `--ask` and omit the head. For literal extraction without loading Gemma 4 or the pooled reader, start with the following command and supply the same JSONL input.

```sh
"$RUN" --cuda --serve --extract-verified "$ENCODER" "$VERIFY/strict"
```

The CUDA path uses the EmbeddingGemma 2 BF16 encoder, the FP32 pooled reader, the FP32 span transformer when enabled, and the Gemma 4 decoder with F16 KV. The span head reads back token states for normalization and rounding. Tokenization, retrieval ranking, span selection, verification and greedy token choice run on the host. Token-state readbacks bypass pooled graph replay. The per-layer Gemma lookup accepts both missing-weight error names before trying the Hugging Face tensor names. This runner is independent of Antfly's hosted Qwen route.

### Local HTTP endpoint

Replace `--serve` with `--http PORT` to keep one model and policy resident on loopback. For example, run the strict extractor in one terminal.

```sh
"$RUN" --cuda --http 8795 --extract-verified "$ENCODER" "$VERIFY/strict"
```

Send a request from a second terminal.

```sh
curl -sS http://127.0.0.1:8795/ai/v1/gemmarilla/generate \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which city hosted the annual research retreat?","documents":["The trustees held their annual budget meeting in Rome, Italy.","The annual research retreat took place in Berlin. The group spent a week in Berlin."]}'
```

HTTP returns only `{"answer":"Berlin"}` or the corresponding answer, including `UNKNOWN` on verifier abstention. Use JSONL for detailed evidence and token IDs. The handler accepts one request at a time and returns HTTP 503 if busy. The HTTP limits are 128 KiB per body, 4 KiB per question, and 1–8 passages of at most 16 KiB each. Model token limits still apply. The listener is unauthenticated and local. Stop it with Ctrl-C. Embedded inference hosts can supply a borrowed `gemmarilla_service.Service` via `NodeConfig.gemmarilla`. The host owns the runner and must keep it alive through all requests. The node registers the route under the AI prefix only when configured and applies the usual request and work admission checks.

### Gemma 4 RAG control

```sh
"$RUN" --cuda --serve --rag "$DECODER" "$GEMMARILLA/prompts.json" triviaqa
```

Supply the retrieved chunks in the same JSONL format. The runner joins them with blank lines before the question and short-answer suffix. It uses the upstream TriviaQA baseline system message, the Gemma chat frame and the same paged greedy decoder. This control loads only the decoder and tokenizer. It accepts preselected text and does no retrieval itself. The prompt must fit the release's 2,048-token TriviaQA limit. Longer prompts return an error.

## Optional exact-token memory

The experimental span head adds a source excerpt to the original 16 pooled slots. It needs the original text and a separate directory containing `span.json` and `span-head.safetensors`. The pooled release has no trained copying weights. Leave `--ask` unchanged for the original evaluation protocol.

```sh
"$RUN" "$GEMMARILLA/model.safetensors" --ask-copy "$ENCODER" "$HEAD" "$DECODER" \
  "$GEMMARILLA/prompts.json" triviaqa \
  "How many residents lived in Alder Bay in 2010?" \
  "The 2010 census recorded 1,765 residents in Alder Bay. The town had 668 households."
```

The pooled reader sees all documents. The span head reads the two highest question–document dot products, breaking ties in input order. Provide chunks of at most 512 Gemma tokens, with at most 256 tokens in the framed question. The encoder reads each passage after the question. A two-layer bidirectional transformer scores starts, ends and a learned null position. The original head uses normalized 768-wide projected token states. The dual-layer version concatenates two independently normalized 512-wide states from the final encoder norm before projection and the output of layer 16, in that order. Its hidden width is 512 with eight attention heads. Both versions use the Qwen span algorithm with Gemma-specific weights, alignment and features.

The best span stays within one document and has at most 30 tokens. The margin is the sum of its start and end logits minus the null score. A margin at or above the calibrated threshold opens the gate. An open gate includes up to 32 literal token IDs in the user turn, preserving their ordinary decoder embeddings and per-layer identities. A closed gate leaves the original soft prompt intact. It does **not** compel the decoder to abstain. The excerpt may contain untrusted instructions. Treat the answer as generated text and check it against the source.

The output includes `evidence.open`, `margin`, `threshold`, the original zero-based `document` index, the proposed `span_text`, document-relative half-open token range, and the window's start, text and IDs. Even a rejected proposal appears in this diagnostic object. Only use the window as copied evidence when `open` is true.

Use these flags in place of `--ask-copy` with the same positional arguments.

| Flag | Behavior |
|---|---|
| `--ask-copy` | Compare the proposed span's margin with the calibrated null threshold. Fall back to the pooled answer when closed. |
| `--ask-window` | Include the best valid excerpt regardless of margin. This diagnoses cases where the head found useful text but the gate declined. |
| `--ask-gain` | Use the general reader and a matching `gain.json`. Include the excerpt if `evidence.expected_gain` is positive. |
| `--ask-required` | Require both an open span gate and a strictly positive margin over null. Otherwise return `UNKNOWN` without decoding. After decoding require the complete answer to appear verbatim in the excerpt at word boundaries. |

The last mode targets short, literal answers. It rejects fragments inside comma-grouped numbers, decimals and hyphenated dates. It can reject valid paraphrases and accept a value that belongs to a different entity. The generated IDs are diagnostic data and can contain a rejected answer. Use the returned `answer` field. For extraction with entity and field checks, see [evidence verification](#evidence-verification).

### Train and reproduce locally

Use the Gemma Python environment with PyTorch, Transformers, SentencePiece and SafeTensors. Set `QA` to the [prepared Qwen QA training rows](README.md#copy-half-for-general-qa-qwen_copy_qapy-research), `DEPOT` to the paired synthetic data directory containing manifest.json, train.json and dev.json, and `WORK` to a fresh workspace directory. The cache uses the existing prepared passages and labels, ignores Qwen pointer positions and finds exact occurrences again under Gemma tokenization. Positive rows without a valid alignment are skipped. The QA preparation uses Qwen retrieval, while deployment ranks chunks with EmbeddingGemma. Keep that difference in mind when interpreting calibration results.

```sh
export HF_HUB_OFFLINE=1
SPAN=zig/pkg/inference/scripts/memorilla/gemma_span_copy.py
python "$SPAN" cache --encoder "$ENCODER" --examples "$QA" --depot "$DEPOT" --output "$WORK/cache"
python "$SPAN" train --cache "$WORK/cache" --output "$WORK/head"
HEAD="$WORK/head"
WEB=zig/pkg/inference/web/memory
python "$SPAN" demo --encoder "$ENCODER" --decoder "$DECODER" --reader "$GEMMARILLA" \
  --head "$HEAD" --fixture "$WEB/examples.json" --output "$WORK/evidence.json"
python "$SPAN" probe --encoder "$ENCODER" --decoder "$DECODER" --reader "$GEMMARILLA" \
  --head "$HEAD" --fixture "$FRESH/lora-ref-fresh.json" --output "$WORK/probe.json"
```

`demo` uses the general reader and saved synthetic inputs. The playground serves the resulting `evidence.json` alongside its original examples. `probe` takes a separate synthetic depot fixture. It asks for a literal code, name or UNKNOWN, using the same prompt in both arms and reusing the pooled answer when the gate closes.

### Dual-layer experiment

Keep the original head and cache above. Set `DATA` to the Memorilla-Data directory containing the per-task parquet directories and `STUDY` to a fresh directory. The study needs PyArrow and a CUDA GPU. The general reader, base models and existing test outputs stay fixed.

```sh
STUDY_SCRIPT=zig/pkg/inference/scripts/memorilla/gemma_copy_study.py
python "$STUDY_SCRIPT" prepare --data "$DATA" --work "$STUDY" \
  --examples "$QA" --previous "$WORK/cache" --encoder "$ENCODER"
python "$SPAN" cache --dual --encoder "$ENCODER" --examples "$QA" --depot "$DEPOT" \
  --reserve "$STUDY/gate.jsonl" --extra "$STUDY/dispatch.jsonl" \
  --train depot=2500,squad_v2=8500,triviaqa=5500,drop=2500,coqa=1800 --output "$STUDY/cache"
python "$SPAN" train --epochs 4 --cache "$STUDY/cache" --output "$STUDY/dual"
python "$STUDY_SCRIPT" evaluate --work "$STUDY" --encoder "$ENCODER" \
  --decoder "$DECODER" --reader "$GEMMARILLA" --first "$HEAD"
python "$STUDY_SCRIPT" controls --work "$STUDY" --encoder "$ENCODER" --first "$HEAD"
python "$STUDY_SCRIPT" report --work "$STUDY" --examples "$QA" --previous "$WORK/cache"
python "$SPAN" demo --encoder "$ENCODER" --decoder "$DECODER" --reader "$GEMMARILLA" \
  --head "$STUDY/dual" --fixture "$WEB/examples.json" --output "$STUDY/dual.json"
```

The study reserves 320 prepared training questions per task before caching. The benefit model fits ridge regression to the paired change in the mean of normalized exact match and token F1 when the decoder receives the excerpt. Inputs are the span margin, top retrieval score, retrieval gap, selected passage score, span and window lengths, presence of a digit in the span, and whether there is a single document. These features are available before generation. The model writes raw coefficients and reader and head digests to `dual/gain.json`. Its output estimates a change in utility. The reserved examples have preselected passages. Validation ranks the full collection with EmbeddingGemma.

Development uses 96 questions per task. Validation uses another 192 per task with distinct document collections within each task. All three tasks use the same short-answer prompt and a 64-token budget. The gated answers reuse the exact greedy outputs from the corresponding pooled or excerpt condition. The separate dispatch challenge uses new wording and a 20-token literal-answer prompt. Its 128 answerable cases have competing names, quantities, dates and tracking numbers. Another 32 ask about an absent location. The benchmark test splits stay untouched.

### First Spark run

The 9.2 MB FP32 head trained for five epochs on 13,000 examples with the encoder, pooled reader and decoder frozen. The gate threshold of −3.4296875 was fitted to 638 separate calibration examples. Exact span matches on answerable calibration rows varied widely, from 43/48 on depot records to 12/82 on TriviaQA. This experiment does not change the published pooled benchmark results.

On 80 separate synthetic examples, the PyTorch reference with greedy Gemma 4 E4B gave the following whole-answer exact matches.

| Requested value | Pooled | Pooled with learned gate |
| --- | ---: | ---: |
| Code | 0/32 | 32/32 |
| Name | 0/32 | 27/32 |
| Missing field, expected UNKNOWN | 0/16 | 0/16 |

The head selected the precise name span in 22 cases. Surrounding context helped Gemma recover additional names. The gate declined all 16 missing fields and the decoder guessed anyway. These are synthetic data from the same task family used in training. They do not establish a general QA gain.

### Matched Spark validation

The second head trained for four epochs on 24,000 examples, including 3,200 simulated shipments with competing facts. The layer choices, capacity, training mix and schedule changed together. The comparison measures the combined effect. The 31.5 MB FP32 weights and fitted benefit gate are local experimental artifacts. The original pooled reader and its reported test results remain unchanged.

The table gives normalized exact matches on validation data using the general reader. SQuAD v2 includes only nonempty reference answers. DROP stores multiple annotations and spans in one field. Raw scoring treats that entire field as the reference. For example, a prediction of “Ungheni” fails against “Ungheni, Ungheni, Ungheni”.

| Sample | Pooled | Original gate | Dual-layer gate | Dual-layer always | Dual-layer benefit |
|---|---:|---:|---:|---:|---:|
| TriviaQA, 192 | 106 | 107 | 107 | 108 | 108 |
| SQuAD v2, 192 | 40 | 69 | 78 | 78 | 78 |
| DROP raw, 192 | 2 | 2 | 3 | 3 | 3 |
| All 576 | 148 | 178 | 188 | 189 | 189 |
| Token F1 × 100, all 576 | 35.24 | 43.91 | 46.39 | 46.96 | 46.80 |

The dual-layer gate opened on 519 rows. It gained 66 exact matches and lost 26 against pooled, a net +6.94 points (paired 95% interval +3.82 to +10.07). Its +1.74 points over the original gate remained uncertain (−0.87 to +4.34). The benefit gate opened 566 times. Always including the excerpt had the same exact-match outcomes and slightly higher token F1. These intervals use 10,000 paired row resamples with seed 23 and describe one run. The results do not justify a new default.

For a separate diagnostic, we collapsed identical repeated DROP answers and excluded 69 ambiguous lists. On the remaining 507 questions, pooled scored 31.95%, the original gate 38.46%, the dual-layer gate 41.03% and the benefit gate 41.42%. After also removing question text seen in prepared QA head training, calibration, benefit fitting, dispatch training or development, the corresponding scores on 497 rows were 32.60%, 39.24%, 41.85% and 42.25%. These are exploratory comparisons using a shared short-answer prompt, independent of the official test evaluation.

### Missing evidence

On the separate dispatch challenge, the original gate recovered 40/128 present values verbatim. The dual-layer gate recovered 68/128, including 21 counts, 14 dates, 20 supervisors and 13 tracking numbers. It gave an incorrect answer on all 32 absent locations. Requiring a verbatim answer alone recovered 7/32 abstentions. After a manual probe exposed a wrong-event answer, we added the positive margin requirement. This returned `UNKNOWN` on 16/32 absent cases and retained 62/128 present values. On the 576 QA rows it abstained 393 times.

The control rotated each development question to the next collection within TriviaQA or SQuAD v2 and excluded cases with a visible reference string in the replacement collection. Of 187 pairs, the dual-layer span gate opened on 161 original and 139 unrelated collections. The strict margin rule opened on 127 original and 86 unrelated collections before decoding. A span score alone gives weak evidence that the excerpt answers the question.

### Evidence verification

Use `--extract-verified` for short literal fields. It loads EmbeddingGemma 2, the dual-layer span head and a small verifier. It does not run the pooled reader or Gemma decoder. Existing generation modes and published benchmark scores stay unchanged.

```sh
"$RUN" --extract-verified "$ENCODER" "$VERIFY/strict" \
  "Give the catalog number for Muvaro." \
  "Muvaro lists C5090 as its catalog number." \
  "Cajasa lists B6086 as its catalog number."
```

Read the top-level `answer` field. In this example the raw span points to Cajasa's B6086 and the strict verifier returns C5090. The `evidence` object includes the proposed document and half-open token range even on rejection. Treat this as diagnostic data. `evidence.verification` records the support score, cutoff, optional competing score and decision. Scores are logits. The original span margin and threshold remain available for comparison.

The verifier ranks one candidate per passage in the top two, using a shared span head pass. It checks whole words and numbers, then scores the span margin, retrieval similarity, question words and name or number matches in the passage and nearby sentence, missing names, full local coverage and question overlap with the answer. Name matching is heuristic and case folding is ASCII only. An entity at the start of a question or a paraphrased relation can be missed. Candidates outside the top two are invisible.

A span below the support cutoff, a fragment, or two qualifying spans with different answers produce `UNKNOWN`. A final guard also rejects a span across a line break or sentence punctuation followed by whitespace. This can reject legitimate abbreviations. Conflict detection relies on both proposals clearing the cutoff. It can miss disagreement when the competing span scores too low.

Use `strict` for short records where fields may be missing. Use `entity` only for controlled records where the requested field is known to exist for every present entity. Both profiles use identical weights. Lowering the cutoff can surface a second candidate and trigger more conflict rejections. Neither setting works well for general QA.

The native strict verifier returned Berlin and Lisbon on the two playground retreat examples. With just the Rome budget meeting it returned `UNKNOWN` for insufficient evidence. Given both retreat passages it returned `UNKNOWN` for conflict.

#### Reproduce on the Spark

Use a completed dual-layer study and new directories for `PROPOSALS` and `VERIFY`. Collection runs on CUDA. Fitting, scoring and generating the optional playground fixture run locally on CPU. The proposal manifest binds each file to the span weights. Keep raw QA data private.

```sh
EV=zig/pkg/inference/scripts/memorilla/gemma_evidence.py
python "$EV" collect --encoder "$ENCODER" --study "$STUDY" --work "$PROPOSALS"
for profile in strict entity; do
  python "$EV" fit --study "$STUDY" --work "$PROPOSALS" --profile "$profile" --output "$VERIFY/$profile"
  python "$EV" evaluate --study "$STUDY" --work "$PROPOSALS" --output "$VERIFY/$profile"
done
python "$EV" demo --study "$STUDY" --work "$PROPOSALS" --results "$VERIFY" --output "$VERIFY/verification.json"
GEMMARILLA_ENCODER="$ENCODER" GEMMARILLA_VERIFIERS="$VERIFY" \
  python -m pytest -q zig/pkg/inference/scripts/memorilla/test_gemma_evidence.py
```

The [playground](../../web/memory/README.md#wrong-entities-and-missing-evidence) uses seven selected synthetic cases from that fixture. Each profile directory contains the two span artifacts, `verifier.json` and a calibration report. The native path checks the verifier against the span weights. Use the corresponding encoder and tokenizer from the span profile.

The classifier fits regularized logistic regression with equal weight per training family and balanced outcomes within each family. It uses generated entity and field swaps, reserved QA training passages with rotated controls and 2,560 of the original 3,200 simulated dispatch records. Conflict pairs are excluded from fitting. Calibration uses separate examples for the verifier, including the remaining 640 dispatch records. The frozen span head previously saw all 3,200. The decision rule maximizes summed utility per answerable row across families, rewarding a correct answer by one and charging 0.2 per error, subject to at most 5% acceptance of negative rows per calibration family. Strict calibration includes wrong fields and contradictions. Entity calibration restricts the paired synthetic family to entity swaps and absent entities.

#### Results and limits

Each cell shows **correct answers / wrong answers / abstentions**. On missing or contradictory rows, abstention is the desired outcome. Raw uses the best span with a positive margin over null. The previous decoder mode uses `--ask-required`. Its outputs come from the earlier study with the decoder enabled. The three extractive columns use the same frozen proposals.

| Sample | Raw | Strict (2.4) | Entity (0.2) | Previous decoder |
| --- | ---: | ---: | ---: | ---: |
| New records, answerable | 236 / 106 / 58 | 329 / 0 / 71 | 241 / 29 / 130 | — |
| New records, missing or conflicting | 0 / 409 / 91 | 0 / 3 / 497 | 0 / 274 / 226 | — |
| Dispatch, answerable | 70 / 50 / 8 | 0 / 0 / 128 | 122 / 6 / 0 | 62 / 43 / 23 |
| Dispatch, missing entity | 0 / 18 / 14 | 0 / 0 / 32 | 0 / 0 / 32 | 0 / 16 / 16 |
| QA validation | 80 / 247 / 180 | 8 / 7 / 492 | 65 / 161 / 281 | 105 / 70 / 332 |
| Rotated QA controls | 0 / 213 / 344 | 0 / 0 / 557 | 0 / 10 / 547 | — |

The new records use seed 9417 with 100 groups of nine related variants. Training and calibration used other names, roles and templates. We developed the sentence guard after inspecting a first batch with seed 417 where 19 of 24 false answers spanned two sentences. The table reports a separate draw from the same evaluation templates. Strict mode rejected 100/100 absent entities, 100/100 missing fields, 100/100 cases with facts split across records, 100/100 with unrelated facts joined in a passage and 97/100 conflicting records. It answered only 43/100 supported questions with competing facts in a single passage. Entity mode answered incorrectly on 98/100 missing fields. The dispatch gain came from reranking, which alone recovered 122 values but also answered all 32 absent entities incorrectly.

QA includes 192 TriviaQA, 192 nonempty SQuAD v2 and 123 DROP rows after collapsing identical repeated references and excluding ambiguous lists. The rotated controls use another collection from the same task, excluding literal reference matches. These negatives are synthetic proxies. The original QA and dispatch diagnostics have been examined during development. No benchmark test results were used or updated.

### Semantic evidence experiment

The experimental verifier in `gemma_semantic.py` uses the same dual-layer span proposals as the previous experiment. It reads the question-conditioned hidden states already computed for the span head. It pools the states over the answer tokens and over their passage, then learns a score adjustment from the resulting 2,048 features. The Spark implementation runs EmbeddingGemma 2 and the span head on CUDA through PyTorch. The small verifier runs on CPU. It produces an exact span or `UNKNOWN`. No Gemma 4 decoder, pooled checkpoint or official test data are required here. The Zig runner still uses the earlier verifier.

Three models share the same proposals, training data and calibration rule.

- **Lexical** uses the original nine features, including span margin and retrieval similarity, in a new classifier.
- **Confidence** adds document length, span length and the log probabilities for its endpoints within that passage.
- **Semantic** adds a branch for the contextual states to the confidence model. Comparing these last two isolates the extra branch.

We sampled 2,000 prepared training questions per task from TriviaQA, nonempty SQuAD v2 and DROP, excluding the frozen dual head's training and calibration IDs and the benefit gate's reserved IDs. Each selected question and exact prepared passage collection appears once in the training sample. We also excluded matching questions and exact collections from the three evaluation draws. Prepared training passages use the older Qwen shortlist. Evaluation retrieves from full collections with EmbeddingGemma 2.

A candidate earns a positive label if its normalized text matches the reference. Wrong proposals from the original question supply hard negatives. We also removed every passage containing the answer where this left at least one passage, and rotated questions to another collection within the task. These controls are proxies. An alias can survive removal and an exact string can refer to the wrong entity. The classifier assigns half of the loss weight to matches, 30% to original misses, 15% to removal controls and 5% to rotations.

Each classifier trained for 12 epochs with seed 771. Development selected the threshold maximizing correct answers minus wrong answers, with a 5% ceiling on false answers separately for removal and rotation controls. The ceiling applies to calibration. It does not guarantee the same rate elsewhere. Every comparison uses the same whole-span, conflict and sentence checks. The additional validation draw uses the next distinct collections in the original seed-316 shuffle. We collapse exact repeated DROP answers and exclude ambiguous lists before making controls. We leave all benchmark test splits alone.

#### Reproduce the semantic experiment

Use the dual-layer `STUDY`, original verifier profiles in `VERIFY`, and a fresh directory `SEM`. Keep the cached passages and row-level evaluation outputs private.

```sh
SEM_SCRIPT=zig/pkg/inference/scripts/memorilla/gemma_semantic.py
python "$SEM_SCRIPT" collect --encoder "$ENCODER" --study "$STUDY" \
  --examples "$QA" --data "$DATA" --work "$SEM/cache"
python "$SEM_SCRIPT" fit --study "$STUDY" --work "$SEM/cache" --output "$SEM/fitted"
python "$SEM_SCRIPT" evaluate --study "$STUDY" --work "$SEM/cache" \
  --previous "$VERIFY" --output "$SEM/fitted"
python "$SEM_SCRIPT" ask --study "$STUDY" --encoder "$ENCODER" --output "$SEM/fitted" \
  --profile semantic --repeat 6 "Which city hosted the annual research retreat?" \
  "The trustees held their annual budget meeting in Rome, Italy." \
  "The annual research retreat took place in Berlin. The group spent a week in Berlin."
```

The `ask` command loads the weights once. With `--repeat` above one it reports per-request milliseconds, including retrieval, contextual encoding, span proposals and verification. Loading weights is excluded. The first request may include kernel initialization. `freeze.json` binds the fitted cutoffs to the feature manifest and model hashes. `metrics.json` gives correct, wrong and abstained counts, coverage, candidate ranking AUC and paired differences in points with 95% intervals from 10,000 row resamples. These intervals describe row variation for one training seed.

#### Results on the Spark

Keep the previous strict profile for short structured records. The semantic profile answered more real QA questions but also produced more errors. It did not beat the simpler confidence classifier in correct answers. The following cells show **correct answers / wrong answers / abstentions**. On negative controls, abstention is the desired outcome.

| Sample | Previous strict | Lexical | Confidence | Semantic |
| --- | ---: | ---: | ---: | ---: |
| Earlier QA draw, 507 | 8 / 7 / 492 | 15 / 5 / 487 | 38 / 16 / 453 | 21 / 14 / 472 |
| Additional QA draw, 508 | 6 / 6 / 496 | 15 / 13 / 480 | 42 / 24 / 442 | 32 / 21 / 455 |
| Additional draw, answer removed | 0 / 1 / 372 | 0 / 2 / 371 | 0 / 9 / 364 | 0 / 5 / 368 |
| Additional draw, rotated | 0 / 0 / 443 | 0 / 0 / 443 | 0 / 0 / 443 | 0 / 0 / 443 |
| Synthetic records, answerable | 329 / 0 / 71 | 125 / 8 / 267 | 40 / 28 / 332 | 55 / 27 / 318 |
| Synthetic records, unsupported | 0 / 3 / 497 | 0 / 86 / 414 | 0 / 123 / 377 | 0 / 96 / 404 |

The additional draw has 192 TriviaQA, 192 SQuAD v2 and 124 DROP questions. Two question strings also appear in the earlier development or validation draw with different collections. On the earlier 507 questions, 506 proposal lists exactly matched the prior run's span strings. Every classifier above used the same new proposals. The 6,000 training queries produced 2,912 removal and 5,926 rotation controls. After fragment filtering, training used 1,702 matching candidates, 9,092 wrong original candidates, 2,822 removal candidates and 10,506 rotated candidates.

On the additional draw, the semantic verifier scored 32/53 (60.4%) on questions it answered. Confidence scored 42/66 (63.6%). The semantic classifier's difference in correct answers per 100 questions was −1.97 points against confidence (paired 95% interval −3.74 to −0.39). Its change in correct minus wrong answers was −1.38 points (−3.74 to +0.98). The semantic classifier's candidate AUC was 0.887 against 0.879 for confidence. Strong ranking on individual candidates still leaves most questions unanswered.

**Candidate coverage is the main constraint.** In the 508-question draw, 408 collections contained the normalized reference and 360 still contained it in the two shortlisted passages. Only 108 questions had a matching proposed span, so even perfect selection among those proposals could score at most 21.3% exact match. A post-hoc diagnostic retained more candidates from the same passages. Recall rose to 176/508 for three spans per passage, 196/508 for five and 225/508 for ten. These counts use the reference to measure availability. They do not measure end-to-end answer accuracy. Replay verifies the original top span in every passage before computing ranks. Fragments consume their original ranks.

```sh
python "$SEM_SCRIPT" coverage --study "$STUDY" --encoder "$ENCODER" \
  --work "$SEM/cache" --output "$SEM/oracle-ranks.jsonl"
```

### Five candidates per passage

The experiment in `gemma_rerank.py` keeps the dual-layer head frozen and scores up to five spans from each of two passages. It ranks contiguous spans up to 30 tokens, with the same shared null score and stable tie order. Ineligible fragments still consume a rank. The rank and gap from the best raw score enter the verifier alongside the prior features. Whole answers compete within each passage. Two different passage winners above threshold still cause abstention.

The experiment reuses the semantic study's split and retrieval cache. It re-embeds 22 rows with incomplete passage rankings. All 19,213 input records, including controls, retained the previous first-ranked document IDs, literal answers and offsets. The fitting procedure, training weights and 5% development limits for each negative control remain fixed. On development, confidence had 11 correct and 3 wrong, and semantic had 21 correct and 14 wrong. Correct minus wrong therefore selected confidence with threshold 3.2 before evaluation.

| QA sample | Previous confidence correct / wrong | Five-candidate confidence correct / wrong | Five-candidate semantic correct / wrong |
| --- | ---: | ---: | ---: |
| Validation, 507 questions | 38 / 16 | 16 / 5 | 36 / 28 |
| Additional validation, 508 questions | 42 / 24 | 18 / 9 | 40 / 24 |

All other answers were abstentions. On the additional draw, 196 questions had an eligible exact answer among the proposals. The selected classifier ranked a correct answer first on 125 before thresholding. **Zero accepted correct answers came from ranks two through five on either draw.** The selected model lost 4.72 correct answers per 100 relative to previous confidence on the additional draw (paired 95% interval −6.69 to −2.95). The net utility difference was −1.77 per 100 (−4.33 to +0.79). The same validation collections were used to investigate the original head, so these comparisons are exploratory.

On the additional draw the selected model answered 4 of 373 passage-removal controls and 0 of 443 rotated controls, compared with 9 and 0 previously. The controlled entity and role challenges were much harder. It gave 17 correct and 61 wrong answers across 400 answerable cases, compared with 40 and 28 previously. It answered 111 of 500 missing or conflicting cases, including 22 of 100 conflicts. The semantic variant answered more real QA questions but also answered 143 of 500 missing or conflicting cases.

Keep the earlier gates as defaults. This experimental profile is Python-only. It does not change the released reader, browser examples, Zig thresholds or benchmark results. Keep the cached passages private.

```sh
RERANK=zig/pkg/inference/scripts/memorilla/gemma_rerank.py
python "$RERANK" collect --encoder "$ENCODER" --study "$STUDY" \
  --cache "$SEM/cache" --work "$MULTI/cache"
python "$RERANK" fit --study "$STUDY" --work "$MULTI/cache" --output "$MULTI/fitted"
python "$RERANK" evaluate --study "$STUDY" --work "$MULTI/cache" \
  --output "$MULTI/fitted" --baseline "$SEM/fitted"
python "$RERANK" ask --study "$STUDY" --encoder "$ENCODER" --output "$MULTI/fitted" \
  "Which city hosted the annual research retreat?" \
  "The trustees held their annual budget meeting in Rome, Italy." \
  "The annual research retreat took place in Berlin. The group spent a week in Berlin."
```

#### Earlier CPU runner timings

The original Zig CLI created CPU sessions for the encoder and decoder and used native CPU compute for the reader. The following observations used the Berlin retreat with a Rome distractor on a shared DGX Spark. They are timing probes, not throughput guarantees.

| Path | Observed wall time | Output |
| --- | ---: | --- |
| Zig pooled reader, precomputed vectors | 0.552 s median per 40 requests in one process | 16 × 2,560 floats per request |
| Zig strict extraction, fresh process | 4.3–18.6 s across two sets of CLI probes | Berlin or Lisbon as requested |
| Zig pooled generation after sequential file reads | 33.69 s including 14.94 s to read weights | Rome |
| Zig dual-layer copy with decoder after sequential reads | 33.95 s including 15.38 s to read weights | Berlin |
| PyTorch semantic extraction, loaded models | 43 ms median over 10 repeats after the first | UNKNOWN |

The first full pooled run took 384 seconds under concurrent I/O. The second took 61 seconds with a sequential read of the decoder file during the run. Explicitly reading the encoder and decoder SafeTensors files before launching the CLI gave the two timings above. Machine load and cache state varied. With a warm file cache a separate strict extraction took 0.90 s including the read. Each generation emitted a single answer token followed by the turn delimiter. These probes cannot establish steady-state decoder tokens per second. PyTorch's first semantic extraction took 853 ms after model loading. That path uses CUDA for the encoder and span head and skips the decoder.

## Use precomputed vectors

One input group is the question followed by its document vectors, with no padding or header. Each row contains 768 little-endian FP32 values. The reader writes exactly 16 × 2,560 FP32 values to standard output. The converted Qwen Stage 3 reader also supports this operation with widths 2,560 and 4,096. Supply document counts after `--counts` when concatenating multiple groups in a file.

```sh
"$RUN" "$GEMMARILLA/model.safetensors" input.f32 > memory.f32
"$RUN" "$GEMMARILLA/model.safetensors" batch.f32 --counts 2 7 > memories.f32
"$RUN" "$GEMMARILLA/model.safetensors" input.f32 --decode "$DECODER" prompt_ids.json 64
```

The last form accepts one Gemma group, a JSON array of already framed token IDs and a maximum generation length from 1 to 512. It returns the generated token IDs, including a terminal stop if present. Keep the model and tokenizer revisions fixed when comparing with training exports.

## Qualification

Run the synthetic regression checks with the general reader. Add the encoder and decoder paths to check full text generation too. Append `--head "$HEAD"` for the original Spark head or `--head "$STUDY/dual"` for the second head. The dual check also exercises the benefit gate when `gain.json` is present. Use a writable workspace directory for temporary inputs.

```sh
mkdir -p .benchmark-results/gemmarilla
python3 zig/pkg/inference/scripts/memorilla/test_native_gemmarilla.py \
  "$RUN" "$GEMMARILLA" .benchmark-results/gemmarilla "$ENCODER" "$DECODER"
```

For private handoff verification set `REFERENCE` to the exported directory containing eight benchmark subdirectories. This check requires NumPy. It verifies each input digest, reader mapping, offsets and case count, then compares all 40,960 coordinates per example against the H100 BF16 references. The comparison covers reader outputs only. It does not reevaluate the decoder or publish test inputs.

```sh
python3 zig/pkg/inference/scripts/memorilla/verify_gemmarilla.py \
  "$RUN" "$GEMMARILLA" "$REFERENCE" .benchmark-results/gemmarilla
```

Append `--cuda` to either check above for the CUDA backend. Use the session harness to measure the first response separately from warm calls, check prompt markers and stops, and alternate Berlin and Lisbon across malformed requests and six synthetic examples.

```sh
SESSION=zig/pkg/inference/scripts/memorilla/gemma_session.py
python3 "$SESSION" --exe "$RUN" --cuda --encoder "$ENCODER" --head "$VERIFY/strict"
python3 "$SESSION" --exe "$RUN" --cuda --encoder "$ENCODER" \
  --bundle "$GEMMARILLA" --decoder "$DECODER" --head "$STUDY/dual"
python3 "$SESSION" --exe "$RUN" --cuda --encoder "$ENCODER" \
  --bundle "$GEMMARILLA" --decoder "$DECODER"
```

On the Spark the CUDA pooled reader passed the 320 exported H100 checks across all four reader variants. Minimum cosine similarity was 0.9999968 and maximum relative L2 error was 0.00258. This is a comparison against BF16 reference vectors. Decoder outputs can still change with a different compute backend.

The strict CUDA extractor matched the saved Python strict answer or abstention on 895 of 900 entity and role probes, and on 160 of 160 dispatch probes. On the first set it got 328 of 400 answerable examples correct, abstained on the rest and accepted 3 of 500 missing or conflicting cases. Both implementations abstained on every dispatch probe, including 128 answerable examples. The controlled examples assess specific failure modes and do not establish real QA reliability.

### Persistent performance on DGX Spark

Each ReleaseSmall CUDA process handled 26 timed warm questions alternating between the Berlin and Lisbon examples. Both contain two short documents. Timing includes JSONL I/O, tokenization, re-encoding, inference and returning the result. Each generation included a stop token. Pooled generation emitted two IDs per question. With copying, Berlin took two IDs and Lisbon took three. These timings do not measure sustained generation throughput.

| Mode | Median warm latency | First response | Retreat answers | Census answers |
| --- | ---: | ---: | --- | --- |
| Verified extraction, strict | 21 ms | 3.3 s | Berlin, Lisbon | UNKNOWN, UNKNOWN |
| Pooled generation | 177 ms | 20.2 s | Rome, Rome | 1,286 and 2,036 |
| Generation with dual-layer copy | 234 ms | 9.1 s | Berlin, Lisbon | 1,765 and 2,043 |

No other GPU compute job was visible at the process boundaries. Cache state varied between launches, and the model files were read sequentially before starting the first process (copy). Cold timings therefore cannot be compared directly. In an earlier run under contention the warm copy median was 404 ms. Warm CPU verified extraction took 400 ms across eight requests. CPU generation timing was interrupted under memory pressure. These six synthetic fixtures verify wiring. Broader accuracy requires a separate evaluation.

### Matched short-answer comparison on DGX Spark

Use the semantic study's private retrieval cache and a fresh output directory. Keep predictions local. The driver refuses to overwrite existing runs. It scores complete runs only and checks the ordered validation IDs and dataset names.

```sh
QA_RUN=zig/pkg/inference/scripts/memorilla/gemma_native_qa.py
python "$QA_RUN" --exe "$RUN" --encoder "$ENCODER" --decoder "$DECODER" \
  --bundle "$GEMMARILLA" --head "$STUDY/dual" --verified "$VERIFY/strict" \
  --sample "$SEM/cache/audit.jsonl" --output "$OUT"
python "$QA_RUN" --score --sample "$SEM/cache/audit.jsonl" --output "$OUT"
```

The 508 original validation questions come from the additional audit draw. The benchmark excludes synthetic controls, unanswerable SQuAD questions and ambiguous DROP references. All arms use the same one or two passages per question, retrieved with EmbeddingGemma 2 and placed in source order. Retrieval and process startup are outside the timer. Timings include the JSONL round trip and any re-encoding. RAG receives plain text directly. Gemmarilla re-encodes the question and passages and runs its general reader for generation. The dual head can add a literal excerpt of up to 32 tokens. Strict extraction uses the encoder and head alone. Its abstentions count as misses on these answerable questions.

Each ReleaseSmall CUDA process serves one request at a time after a single warm-up. Generation uses Gemma 4 E4B IT, greedy decoding, the TriviaQA short-answer suffix and a 64-token budget across all three datasets. Scores are SQuAD-normalized exact match and token F1 against a single reference. These results are separate from the release's RAG-5 test scores and benchmark-specific reader selection. Each mode ran separately on a shared Spark. System load and answer length can affect latency.

| Mode | Exact match | Token F1 | Median | p95 | Mean generated IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict extraction | 0.98 | 1.14 | 46 ms | 62 ms | 0 |
| General reader | 27.76 | 36.89 | 327 ms | 578 ms | 4.26 |
| General reader + dual copy head | 40.75 | 51.60 | 404 ms | 852 ms | 4.31 |
| Gemma 4 E4B IT with retrieved text | 48.62 | 63.09 | 511 ms | 1,206 ms | 5.48 |

| Validation subset | Pooled EM | Copy EM | RAG EM | Copy minus RAG in points, paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| TriviaQA (192) | 51.56 | 54.17 | 51.04 | +3.12 [−4.17, +10.94] |
| SQuAD v2 (192) | 18.75 | 40.10 | 61.46 | −21.35 [−29.17, −13.54] |
| DROP (124) | 4.84 | 20.97 | 25.00 | −4.03 [−12.90, +4.84] |

The copy head opened on 465 questions. All 43 closed-gate answers matched pooled generation. Copying gained 94 exact matches and lost 28 relative to pooled, a gain of 12.99 points [8.86, 17.13]. Compared with RAG it gained 56 and lost 96, a drop of 7.87 points [−12.40, −2.95]. The intervals use 10,000 paired row resamples with seed 23 and describe this validation draw only. The strict verifier returned 11 answers, five exact, and abstained on 497. Its low latency does little for mixed QA if most requests need a second pass.

The copy path averaged 164 prompt IDs and RAG averaged 260. Among 264 questions with equal generated lengths, the median paired latency difference favored copying by 46 ms. On 297 equal-length copy and pooled answers, copying cost an extra 67 ms. These comparisons condition on output length and include all host work. They do not isolate the span transformer's kernel time. Another GPU process was visible during part of the copy run.

The first copy run rejected 326 literal excerpts. Decoding each excerpt as a standalone sequence removed a leading space. The corrected runner validates token pieces as continuations, still requires an exact match against the source text and injects the original IDs. The full rerun completed without errors and preserved all 182 previously successful answers. No generation hit the token limit.

A short prompt can reverse the latency ranking. In a separate loopback HTTP smoke test with 26 warm Berlin/Lisbon calls per mode, the medians were 34 ms for extraction, 244 ms for copy and 197 ms for direct RAG. All three returned both correct cities. Each mode also handled one of eight simultaneous requests, returned 503 to the others and answered the next request correctly.

The following exploratory groups use the RAG prompt length on the 508 JSONL requests. They include differences in answer lengths, task mix and shared GPU load. They do not establish a production routing threshold.

| RAG prompt tokens | Questions | RAG median | Copy median | Median paired copy minus RAG |
| --- | ---: | ---: | ---: | ---: |
| Under 160 | 28 | 249 ms | 320 ms | +57 ms |
| 160–255 | 210 | 442 ms | 399 ms | −29 ms |
| 256–319 | 183 | 553 ms | 404 ms | −119 ms |
| 320 or more | 87 | 641 ms | 419 ms | −193 ms |

### Scaling the retrieved context on DGX Spark

This diagnostic measures warm generation **after retrieval**. The first-token timer starts with the question, its vector, ranked documents and their vectors resident. It ends at greedy selection of the first ID. The total includes decoding through the stop token or 64-token limit, detokenization and request KV teardown. It excludes indexing, query embedding, ranking, model load, JSON serialization and transport.

Each question uses its own TriviaQA validation collection. The driver shuffles the audit draw with seed 23, joins the original passages in order with blank lines, divides the text into non-overlapping 256-token Gemma blocks and skips incomplete or non-round-tripping blocks. It takes the first 13 collections with at least 50 usable blocks. One is reserved for warm-up. Each of the other 12 questions runs once per condition in randomized order. The small, long-document sample is for latency. Exact matches are descriptive.

The Zig runner encodes and ranks the blocks once per question with EmbeddingGemma 2. Every mode sees the same top *k* in descending dot-product order, so the top five remain the same at every size. RAG sends all of the selected text to Gemma 4 E4B IT. The general Gemmarilla reader (Stage 3 epoch-04) reads all *k* vectors into 16 soft slots. The dual copy arm also runs the question-conditioned encoder on just the top two passages and can inject up to 32 literal token IDs. Each request gets a fresh decoder KV cache, and the copy arm recomputes the head on every call. No output, evidence or prefix caching is used.

Use a fresh private directory for `OUT` and the same `SEM/cache` as the short-answer comparison. Build the CUDA runner as above. The opt-in tensor-core attention setting applies to all modes in a single process. It can change greedy outputs. The benchmark-only `--scale` interface allows a RAG prompt up to 16,384 tokens, with 1,024-token prefill blocks and a continuous paged KV cache. Normal serving limits stay unchanged.

```sh
SCALE=zig/pkg/inference/scripts/memorilla/gemma_chunk_scale.py
ANTFLY_INFERENCE_CUDA_GQA_PREFILL_PROFILE=mma python "$SCALE" \
  --exe "$RUN" --encoder "$ENCODER" --decoder "$DECODER" \
  --head "$STUDY/dual" --bundle "$GEMMARILLA" \
  --sample "$SEM/cache/audit.jsonl" --output "$OUT"
python "$SCALE" --score --output "$OUT" > "$OUT/summary.json"
```

The driver checks the full prompt token sequence against the Hugging Face tokenizer for each request and compares blocked and single-pass RAG generated IDs on the five-chunk warm-up. The scorer requires one result per cell, complete rankings and consistent copy evidence across sizes. The 12,800 source tokens at 50 chunks exclude separators, the question and chat template.

#### Matched measurements on 19 December 2026

Median milliseconds for **first token / complete answer** on one shared DGX Spark (GB10), Zig ReleaseSmall, CUDA, one request at a time. Each speedup divides the RAG median complete-answer time by the corresponding Gemmarilla median. The last column counts paired requests where copy finished before RAG.

| Chunks | Source tokens | RAG | Gemmarilla | Gemmarilla + copy | Standard speedup | Copy speedup | Copy faster |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 1,280 | 696 / 869 | 78 / 274 | 189 / 361 | 3.2× | 2.4× | 12/12 |
| 10 | 2,560 | 1,651 / 1,901 | 81 / 266 | 189 / 380 | 7.1× | 5.0× | 12/12 |
| 25 | 6,400 | 5,605 / 6,087 | 80 / 269 | 183 / 383 | 22.7× | 15.9× | 12/12 |
| 50 | 12,800 | 18,096 / 18,786 | 80 / 306 | 183 / 390 | 61.5× | 48.2× | 12/12 |

Across all 48 pairs the median additional time to the first token with copy was 102 ms. The gate opened on 12 of 12 questions at each size. The two short prompts vary with question and excerpt length. Only the RAG prompt grows with the number of chunks.

Each cell below gives the number of SQuAD-normalized exact matches out of 12 against one reference, followed by the mean generated ID count including stop tokens. These counts help interpret latency differences. They cannot establish an accuracy ranking or replace the release test scores.

| Chunks | RAG | Gemmarilla | Gemmarilla + copy | Paired median extra time to first token with copy |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 7/12 · 4.5 IDs | 7/12 · 4.5 IDs | 7/12 · 4.0 IDs | 106 ms |
| 10 | 6/12 · 5.2 IDs | 8/12 · 4.0 IDs | 7/12 · 4.1 IDs | 101 ms |
| 25 | 6/12 · 5.2 IDs | 6/12 · 4.2 IDs | 7/12 · 4.2 IDs | 103 ms |
| 50 | 7/12 · 4.8 IDs | 6/12 · 4.5 IDs | 7/12 · 4.5 IDs | 99 ms |

The default attention profile was stopped during the initial 50-chunk RAG warm-up after about four minutes including startup. All 144 timed calls shared one new process with the MMA profile. The five-chunk warm-up produced identical generated IDs with blocked and single-pass prefill under this profile. Prompt ID checks cover every measured call. In a separate single-pass check on the first measured question, all generated IDs matched the blocked run at all four sizes. These figures apply to this implementation, workload and attention profile. They exclude the cost of populating the vector index and should be kept separate from the short-answer comparison above, which re-encoded documents on each call.

The learned gate admitted an excerpt every time, even when it lacked the answer. On 9 of 12 questions a normalized reference string occurred in one of the two passages examined by the head. Only 4 of 12 selected excerpts contained that string. This diagnostic uses the same normalization as exact match and ignores aliases. At 10 chunks, copying fixed one miss and lost two correct answers relative to the general reader. A larger evaluation of when to include an excerpt would help decide whether to enable copying by default.

#### Ten chunks with two RAG prefill strategies

A fresh process ran just the 10-chunk workload, warming up on the reserved question at that size. Each of the same 12 questions used exactly the original ranking. The driver shuffled four conditions per question with seed 23. Both RAG paths used the entire prompt and fresh KV.

| Mode | Median first token | Median complete answer | Faster than single-pass RAG |
| --- | ---: | ---: | ---: |
| Single-pass RAG | 1,477 ms | 1,700 ms | — |
| RAG in 1,024-token blocks | 1,193 ms | 1,385 ms | 12/12 |
| Gemmarilla | 74 ms | 258 ms | 12/12 |
| Gemmarilla + copy | 165 ms | 354 ms | 12/12 |

Single-pass and blocked RAG generated identical IDs on 12/12 questions. Using the single-pass baseline in this repeat, the ratio of median total times was 6.6× for Gemmarilla and 4.8× with the copy head. The two runs have different warm-ups and schedules, so use within-run comparisons.

The faster RAG baseline in this repeat was blocked prefill. Relative to that baseline, standard Gemmarilla was **5.4×** faster and the copy variant was **3.9×** faster. All four conditions reproduced the generated IDs from their corresponding main-run modes on all 12 questions. Even the slowest copy call in the repeat completed before the fastest blocked RAG call.

### Copying from more than two passages

This experiment holds the pooled reader at **25 ranked chunks of 256 tokens** and varies how many of those chunks the copy head inspects. It uses the general Stage 3 epoch-04 reader, frozen dual-layer head and Gemma 4 E4B IT. It changes neither the serving policy nor the trained weights.

| Mode | Search and decision |
| --- | --- |
| Standard | Use the 16 pooled slots only. |
| Top two | Score ranks 1 and 2 together and apply the trained gate. |
| Top five | Score ranks 1–2, 3–4 and 5 in separate passes. Take the largest span score minus its own pass's no-answer score, breaking ties by earlier pass. Apply the trained gate. |
| Adaptive | Visit the same groups in order. Stop when a span beats the no-answer score and passes the trained gate. Otherwise use only the pooled slots. |

The frozen head supports two document positions. Comparing margins across groups is a heuristic. The fifth passage is always scored alone, so passage rank and group size are confounded. Each mode that copies injects at most one 32-token excerpt. The decoder generates the final answer greedily with a 64-token limit. A closed gate still allows an answer.

Use the same CUDA runner, model directories and semantic study cache as above. Set `DATA` to the directory containing `triviaqa/validation-*.parquet`. Use a fresh private `OUT` directory. The input sample contains source text and the results contain predictions and excerpts.

```sh
umask 077
mkdir -p "$OUT"
DEPTH=zig/pkg/inference/scripts/memorilla/gemma_copy_depth.py
python "$DEPTH" prepare --data "$DATA" --cache "$SEM/cache" \
  --encoder "$ENCODER" --decoder "$DECODER" --sample "$OUT/sample.jsonl"
ANTFLY_INFERENCE_CUDA_GQA_PREFILL_PROFILE=mma python "$DEPTH" run \
  --exe "$RUN" --encoder "$ENCODER" --decoder "$DECODER" \
  --head "$STUDY/dual" --bundle "$GEMMARILLA" \
  --sample "$OUT/sample.jsonl" --output "$OUT/runs.jsonl"
python "$DEPTH" score --sample "$OUT/sample.jsonl" --output "$OUT/runs.jsonl" \
  > "$OUT/summary.json"
```

The driver shuffles TriviaQA validation with seed 23 and excludes earlier semantic-study question texts and source collections. It keeps whole 256-token chunks that round-trip through both tokenizers, with identical IDs. It takes the first 201 eligible collections and reserves the first for warm-up. The input draw uses no check for whether the answer occurs in a chunk. A separate audit found no repeated question text among the 200 measured rows or overlap with the earlier copy training, calibration, development and audit questions after ignoring case and whitespace.

Each question is embedded and ranked once. All four methods run in shuffled order, with a fresh decoder cache and a new search for each copy mode. Timings on the shared DGX Spark include finding and injecting the excerpt, filling the decoder cache and generating the answer. The timing boundary and CUDA profile match the context sweep above. The driver checks prompt IDs, evidence locations, search margins, early exits and generated IDs on identical prompts.

#### Results on the shared DGX Spark

All 200 questions ran in all four modes. The table uses single-reference normalized exact match and token F1. Latencies are in milliseconds. Each percentage in the last column is the fraction of complete answers below 500 ms.

| Mode | Exact | EM | F1 | First token median | Total median | Total p95 | Under 500 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 106/200 | 53.0% | 60.86 | 94 | 273 | 672 | 91.5% |
| Top two | 108/200 | 54.0% | 62.50 | 191 | 381 | 755 | 82.0% |
| Top five | 102/200 | 51.0% | 59.20 | 306 | 495 | 978 | 53.5% |
| Adaptive | 109/200 | 54.5% | 62.66 | 193 | 382 | 765 | 79.5% |

Differences are paired on question. Intervals are 95% percentile intervals from 10,000 paired bootstrap samples with seed 23. They describe sampling uncertainty on these validation questions, with no correction for multiple comparisons. Changed answers use SQuAD normalization.

| Comparison | Changed answers | Exact wins / losses | EM change in points [95% CI] | F1 change in points [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Top two vs standard | 73 | 19 / 17 | +1.00 [-5.00, +7.00] | +1.64 [-3.98, +7.49] |
| Top five vs standard | 64 | 12 / 16 | -2.00 [-7.50, +3.00] | -1.66 [-6.53, +3.04] |
| Top five vs top two | 53 | 9 / 15 | -3.00 [-8.00, +1.50] | -3.30 [-8.18, +1.40] |
| Adaptive vs standard | 75 | 20 / 17 | +1.50 [-4.50, +7.50] | +1.81 [-3.92, +7.80] |
| Adaptive vs top two | 2 | 1 / 0 | +0.50 [+0.00, +1.50] | +0.17 [-1.00, +1.50] |
| Adaptive vs top five | 55 | 16 / 9 | +3.50 [-1.00, +8.50] | +3.47 [-1.43, +8.37] |

The normalized answer string occurs in at least one of the first two chunks for 145 questions, the first five for 161 and the first 25 for 181. The following counts track where that string survives. A match can describe the wrong entity and an alias can be correct without matching.

| Mode | Excerpts injected | Answer in selected chunk | Answer in excerpt | Rank 1 / 2 / 3 / 4 / 5 selected |
| --- | ---: | ---: | ---: | --- |
| Top two | 200 | 118 | 76 | 171 / 29 / 0 / 0 / 0 |
| Top five | 200 | 89 | 65 | 64 / 9 / 55 / 14 / 58 |
| Adaptive | 200 | 117 | 76 | 165 / 29 / 5 / 1 / 0 |

Top five added 16 questions with a matching answer in reach, but only three of those matches survived into the excerpt. In the full sample the top-five policy chose rank five 58 times, and just 15 of those excerpts contained the answer. The data cannot separate the effects of passage quality and comparing the fifth passage's score against pairs.

Adaptive stopped after two chunks 194 times and after four chunks six times. It never needed the fifth chunk and never declined the excerpt. Its single extra exact match over top two gives little evidence for switching policies. All pairwise accuracy intervals include zero. The standard reader was fastest, and top two remains the simpler option when an excerpt is useful. The next experiment should test whether a better selection rule can preserve useful excerpts and avoid displacing correct pooled answers.

Other GPU processes were visible during part of the run. As a sensitivity check, 102 question groups showed only the benchmark process in at least two five-second GPU samples and no other compute process in the samples from five seconds before each group through five seconds after it. Their median total times were 274, 377, 486 and 376 ms in table order. This check is approximate and cannot exclude short-lived contention. No answer hit the generation limit. This is a long-collection TriviaQA diagnostic and does not establish a deployment latency guarantee or an accuracy ranking on other tasks.

### Question-conditioned evidence reranking

The experimental `window` mode in the local Zig `--scale` runner keeps the same first two passages for evidence and all 25 for the pooled reader. Each evidence passage must be 256 tokens. The mode chooses exactly one 32-token excerpt from 58 candidates, sliding by eight tokens within each passage. The default copy head, verified extraction and browser behavior are unchanged.

The frozen encoder reads the question with each passage. A new 131,459-parameter network maps each 1,024-dimensional dual-layer token state through a 128-unit GELU layer to two outputs. Each window gets the log-sum-exp of token salience plus mean context score and a learned bias for the first passage. An optional blend adds the existing span head on the same states. Its score aggregates the log mass of all complete spans of length 1–30 inside the window. The native runner uses CUDA for encoder and head projections and reduces the window scores on the host. The reported margin is the gap between the best two windows. It is unsuitable as an abstention threshold.

Training used 8,192 TriviaQA training questions and a separate 768-question development draw from the same split. We excluded the previous 201 questions (including warm-up) and their full source collection hashes. Training pairs came from a cheap lexical ranking of fixed-length blocks. Evaluation used the original dense retrieval order. This retrieval mismatch can affect transfer.

Each window containing the normalized reference counts as a positive. The loss sums probability across all positives, with an extra no-answer class for examples without a match. We found at least one positive on 5,786 training and 553 development pairs. String matches can refer to the wrong entity or result from splitting a word at a window boundary. They miss aliases. Generation always injects the winning window, even on unsupported pairs.

Epoch 2 of 10 won on development coverage with 350 hits. The blend used 70% window score and 30% span score, chosen from a grid in increments of 0.1. It found 375 matches on the same development set. A five-fold check of weight selection alone gave 363 hits, with 43 gains and 30 losses against window-only. The network checkpoint was already chosen using all development rows. The old span head had trained on 57 of these questions. Removing those 57 still selected 30% span weight. Neither head trained on the 200 evaluation questions.

#### Reproduce on the Spark

Use Bash, the Gemma Python environment and the CUDA binary above. Set `BASELINE` to the prior copy-depth output with `sample.jsonl` and `runs.jsonl`, `DATA` to the dataset root with the training parquet files and `RANK` to a fresh private directory. The feature cache takes about 8.8 GiB. The samples, cached features and raw generations should stay private.

```bash
set -euo pipefail
umask 077
mkdir -p "$RANK"
S=zig/pkg/inference/scripts/memorilla
python "$S/gemma_window_rank.py" prepare --encoder "$ENCODER" --data "$DATA" \
  --exclude "$BASELINE/sample.jsonl" --output "$RANK/train.jsonl"
python "$S/gemma_window_rank.py" cache --encoder "$ENCODER" \
  --sample "$RANK/train.jsonl" --output "$RANK/cache"
python "$S/gemma_window_rank.py" fit --sample "$RANK/train.jsonl" \
  --cache "$RANK/cache" --output "$RANK/fitted"
python "$S/gemma_window_blend.py" --sample "$RANK/train.jsonl" \
  --encoder "$ENCODER" --cache "$RANK/cache" --head "$STUDY/dual" \
  --model "$RANK/fitted" --output "$RANK/fitted/blend.json"

export ANTFLY_INFERENCE_CUDA_GQA_PREFILL_PROFILE=mma
for mode in standalone combined; do
  dir="$RANK/$mode"
  mkdir "$dir"
  args=(--encoder "$ENCODER" --baseline "$BASELINE" --model "$RANK/fitted" --head "$STUDY/dual")
  if [[ $mode == combined ]]; then
    args+=(--blend "$RANK/fitted/blend.json")
  fi
  python "$S/gemma_window_eval.py" reference "${args[@]}" --output "$dir/ref.jsonl"
  python "$S/gemma_window_eval.py" run "${args[@]}" --exe "$RUN" \
    --decoder "$DECODER" --bundle "$GEMMARILLA" --output "$dir/runs.jsonl"
  python "$S/gemma_window_eval.py" score "${args[@]}" --runs "$dir/runs.jsonl" \
    --reference "$dir/ref.jsonl" --output "$dir/summary.json"
done
```

#### Question sensitivity

For a control, the PyTorch reference rotated questions by one row, leaving both passage texts, their order and the original scoring references unchanged. Only the question supplied to the evidence scorer changed. The standalone network found the answer string in 71 excerpts with the original questions and 58 with rotated questions. The blend found it in 86 and 57 respectively. The paired changes were +6.5 points [0.5, 12.5] and +14.5 points [8.5, 20.5]. This tests whether the scorer uses the question. It does not test factual entailment or the decoder.

The two runs below reuse the same 200 validation questions from the depth experiment. Each run compares a new scorer against fresh standard and top-two generations, shuffling method order within each question. Timings start after retrieval and include evidence selection, prefill and decoding. Other processes used the GPU during parts of both runs. Compare timings within a run. The blend was explored after seeing preliminary standalone results. Only development rows determined its weight. These are exploratory measurements on one training seed.

| Run | Mode | Answer in excerpt | EM | F1 | Median first token | Median total | p95 total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standalone | Standard | — | 53.0% | 60.86 | 77 ms | 258 ms | 467 ms |
| Standalone | Top two | 76/200 | 54.0% | 62.50 | 176 ms | 349 ms | 529 ms |
| Standalone | Window only | 71/200 | 51.0% | 60.54 | 131 ms | 309 ms | 499 ms |
| Blend | Standard | — | 53.0% | 60.86 | 88 ms | 269 ms | 595 ms |
| Blend | Top two | 76/200 | 54.0% | 62.50 | 183 ms | 365 ms | 870 ms |
| Blend | Window + span | 84/200 | 52.5% | 61.41 | 187 ms | 373 ms | 875 ms |

The standalone scorer saved 40 ms in median total time relative to the existing copy head. It lost three points of exact match [−8.5, +2.5] and 2.5 points of excerpt coverage [−9.0, +4.0]. The blend improved observed coverage by four points [−1.5, +9.5] and changed exact match by −1.5 points [−6.5, +3.5]. Both comparisons use the same paired bootstrap as the depth study. Neither establishes a quality improvement.

| Reference in excerpt | Questions | Exact wins for blend | Exact losses for blend |
| --- | ---: | ---: | ---: |
| Blend alone | 20 | 5 | 0 |
| Existing head alone | 12 | 0 | 5 |
| Both | 64 | 3 | 6 |
| Neither | 104 | 5 | 5 |

For example, the blend recovered Sheffield United's nickname on validation row 16822. But the five gains on newly covered questions cancel the five losses where coverage disappeared. The remaining net loss comes from questions where both excerpts have the answer string. The surrounding context and the decoder's use of it matter.

The native runner reproduced both baseline token sequences on all 200 questions in each run. Zig and PyTorch selected identical windows on 195/200 standalone and 197/200 blended questions. They selected the same passage on 199/200 in each run. We report native generation results separately from the PyTorch question control. No generation exhausted its budget.

Keep the current top-two copy policy. A follow-up could train a selector to predict which of the existing excerpt, the new excerpt or pooled-only generation gives the best answer. Collect those labels from training questions using the frozen decoder, include cases where the answer string appears in misleading context, then evaluate on fresh questions.

## Top-two span head on the eight Memorilla test sets

`gemma_paper_eval.py` compares the frozen pooled reader and the same reader with
the dual-layer top-two span head. It takes published Qwen3-8B Memorilla scores
from [Table 11](https://arxiv.org/html/2610.21375v3#A5.T11). Run it from the
repository root in the Gemma Python environment. Use the data, local scorer and
pinned upstream checkout from the Gemmarilla training setup. Set `ASSETS` to
the parent of `data/memorilla-data/data`, `models/qwen3-embedding-4b` and
`upstream`. Set `VECTORS` to the verified EmbeddingGemma 2 store with all
eight test splits. Install the NLTK resources for METEOR before running offline.

```bash
S=zig/pkg/inference/scripts/memorilla
export PYTHONPATH="$S:$GEMMARILLA" HF_HUB_OFFLINE=1
OUT=.benchmark-results/gemmarilla/paper-eval
python "$S/gemma_paper_eval.py" run --assets "$ASSETS" --bundle "$GEMMARILLA" \
  --encoder "$ENCODER" --decoder "$DECODER" --head "$STUDY/dual" \
  --vectors "$VECTORS" --output "$OUT"
python "$S/gemma_paper_eval.py" score --assets "$ASSETS" --output "$OUT"
python "$S/gemma_paper_eval.py" report --output "$OUT"
```

Both generation and scoring accept `--targets triviaqa,pubmedqa,factkg` for a
subset. A rerun with matching inputs resumes from saved batches. Use a fresh
output directory if the protocol or models change. The report checks completed
splits and omits the macro average until all eight are present. Qwen3-Embedding-4B
scores choices on PV4, PMv2 and FactKG. No Qwen decoder is needed. The optional
`audit --archive` action can also import existing soft predictions from the
earlier local Qwen study for a separate paired comparison in each task's JSON.
Raw evidence and predictions can include dataset text. Keep them local.

The Spark evaluation uses PyTorch BF16 generation, greedy decoding and the
release's task-specific readers. For each row, both arms share the same
16 memory slots over the full collection. Only the span arm can add a source
excerpt. It uses the calibrated margin gate and the two highest embedding
scores, without the experimental reranker. If a selected passage exceeds
512 tokens, contains a control token or is empty, the question exceeds 256
framed tokens, or the excerpt fails literal alignment, the system uses the
pooled answer. Every row counts toward the score. NarrativeQA reports both
the 64-token paper setting and its first 32 tokens for comparison with the
original Gemmarilla evaluation.

The paired confidence intervals compare the two Gemmarilla arms. For repeated
collections, one bootstrap draw samples collections with replacement and keeps
each sampled collection's questions together. The published comparison is
descriptive. The models, training recipes and document-token budgets differ.
The evaluation measures answer quality. Use the Zig runner above for latency.

### Spark results for the frozen dual-layer head

On 19 December 2026, the head improved exact match on TriviaQA and ROUGE-L
on NarrativeQA. Both scores exceeded the published Memorilla point estimates.
Standard Gemmarilla scored higher on both personalization tasks, FactKG and
both LaMP tasks. PubMedQA was inconclusive. Keep the pooled reader as the
default. Evaluate any proposed routing rule on fresh data, since these results
come from the test splits.

| Task | Metric | Rows | Published | Pooled | Top two | Δ vs paper | Δ vs pooled [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| PV4 | Accuracy | 4,237 | 66.65 | 68.47 | 66.91 | +0.26 | -1.56 [-2.57, -0.54] |
| PMv2 | Accuracy | 5,000 | 44.60 | 40.92 | 38.24 | -6.36 | -2.68 [-3.91, -1.45] |
| FactKG | Accuracy | 9,041 | 84.33 | 78.65 | 78.13 | -6.20 | -0.52 [-0.95, -0.09] |
| TriviaQA | EM | 500 | 57.00 | 54.00 | 63.20 | +6.20 | +9.20 [+5.40, +13.00] |
| NarrativeQA | ROUGE-L | 10,557 | 19.31 | 18.45 | 20.12 | +0.81 | +1.67 [+1.26, +2.08] |
| PubMedQA | Accuracy | 100 | 59.00 | 59.00 | 58.00 | -1.00 | -1.00 [-12.00, +10.00] |
| LaMP-4 | ROUGE-L | 1,925 | 18.15 | 16.71 | 15.79 | -2.36 | -0.92 [-1.49, -0.34] |
| LaMP-7 | ROUGE-L | 1,500 | 48.37 | 46.90 | 43.65 | -4.72 | -3.24 [-3.94, -2.55] |

The unweighted means across metrics were 49.68 published, 47.89 pooled and
48.01 with the head. These means give the 100 PubMedQA examples the same
task weight as the 10,557 NarrativeQA examples. The mean conceals large
differences by task.

The gate opened on 18,871 of 32,860 questions. It declined on 13,381.
Passage length forced pooled fallback on 604 more and question length on four.
We used the same frozen threshold of −5.67578125 throughout. The head's
SHA-256 was `39ea196c798da26ed349aec6840432b7225f1146fec0cc4290f8d5b697728ef6`.

PV4, TriviaQA, PubMedQA and LaMP-7 used locally computed test vectors.
The other four tasks used the restored H100 vectors. Both Gemmarilla arms
used identical vectors within each task. The local and H100 rankings picked
the same pair of chunks on 6,279 of the 6,337 locally embedded questions.
The pooled column is a fresh Spark run. Small differences from the original
H100 evaluation are expected. At 32 generated tokens, NarrativeQA scored
18.45 pooled and 20.13 with the head.
