# Latent memory for the EmbeddingGemma 2 / Gemma 4 pair

**Launch status, 2026-12-15.** Start Gemmarilla at [section 7.9](#79-commands-for-the-2-gpu-vm-in-order).
Section 7 is the active plan. Sections 1–6 record earlier experiments and
proposals. Start from a fresh pooled reader with 16 soft slots and frozen
EmbeddingGemma 2 and Gemma 4 E4B. GPU equivalence, BF16 parity and throughput
are pending. The older local Stage 1 checkpoint is incompatible.

## 1. Why the recipe transfers

Snapping makes the memory sixteen real decoder tokens, so the decoder is never
trained and any frozen instruct model that reads short text records works.
What is trained: the reader (two cross-attention blocks), the copy head and an
encoder LoRA, with the lexical token-CE recipe against the decoder's embedding
table. The copy head requires encoder and decoder token ids to coincide.

## 2. Step 1 probes (2026-11-12)

**Tokenizer sharing.** `google/embeddinggemma-2` `tokenizer.json` and the Gemma 4
tokenizer (from the local `gemma-4-E4B-it-qat-q4_0-unquantized-assistant`
directory) have identical vocabularies: 262,144 token-to-id entries, no
differences either way; both sample records encode to the same ids. The copy
head and word completion carry over unchanged. (The two files differ in
post-processor bytes, not in vocabulary.)

**Readability.** Gemma 4 E4B (QAT q4_0 GGUF, Zig CUDA runtime,
`antfly inference generate --disable-thinking`, copy17 system prompt with the
record inlined as `Memory<record>     Memory` ahead of the question):

| record | question | answer |
|---|---|---|
| ` code Kg9-009369 at Mozeba Depot` | code for Mozeba Depot | `Kg9-009369` |
| ` key holder Komode Tuloco at Kopene Depot` | key holder at Kopene Depot | `Komode Tuloco` |
| ` code Kg9-009369 at Mozeba Depot` | key holder at Mozeba Depot | `UNKNOWN` |
| ` code Ly5-009275 at Mozeba` (cut site) | code for Mozeba Depot | `Ly5-009275` |
| ` code Zx5-005023 at Nerute Depot` | code for Kopene Depot | `UNKNOWN` |
| ` key holder Gemebo Bunoka is Z Zehisi Depot` (garbled) | key holder at Zehisi Depot | `Gemebo Bunoka` |

Six for six, including the cut-site and garbled records that the F32 Qwen3-8B
decoder got wrong. Because snapped slots are real tokens, the Gemma decoder
can be driven with a plain text prompt; no embedding-row injection is needed
for the text path.

**Zig plumbing survey (what exists, what is new).**
- EmbeddingGemma 2: hidden 512 with a learned 512->768 projection, 24 layers,
  bidirectional (no self-context doubling needed), 8192-token budget, media
  (image up to 280 soft tokens, video 140/frame, audio ~1020) spliced as rows
  of the same sequence. CUDA path returns pooled vectors only and is BF16-only;
  no per-token output and no intermediate-layer tap exist on CUDA (native and
  Metal return per-token 768-wide projected rows). New plumbing: CUDA per-token
  output (stop before the mean-L2 kernel) and a layer tap, as done for Qwen in
  `gpt.zig`.
- Gemma 4: E2B hidden 1536, E4B 2560, 12B 3840; GGUF QAT is the production
  format, HF safetensors also load. The Memorilla soft-prompt path is
  Qwen-only (embedding scale, PLE, softcap are rejected); the text route makes
  that irrelevant for snapped memories. No strict-F32 Gemma CUDA profile exists;
  a research profile would be BF16 and needs its own precision decision.
- Training: native Zig LoRA exists for both models but only with pooled
  contrastive (encoder) or causal-LM (decoder) losses; the per-token reader and
  copy head need the Python trainer. The Memorilla trainer pins
  transformers 4.53.3, too old for Gemma 4 / EmbeddingGemma 2 (5.x required).

## 3. Prerequisites for step 2 (training on the existing corpus)

1. BF16 Gemma 4 weights for training: `google/gemma-4-E4B-it` and
   `google/gemma-4-12B-it` are NOT gated on the Hub (checked 2026-11-12), so
   E4B downloads anonymously into the shared asset root
   (`plan-memorilla-native-memory/.benchmark-assets/memorilla/models/gemma-4-e4b-it`).
   E4B text geometry from its config: hidden 2560, 42 layers, 8 query / 2 KV
   heads (head_dim 256), vocab 262144, tied embeddings, per-layer input width
   256, final logit softcap 30, sliding window 512. EmbeddingGemma 2 BF16 is
   local (`.worktrees/fix-cuda-audio/.models/embeddinggemma2`, 1.49 GB).
2. A Python environment on transformers 5.x: `.venv-gemma` in this worktree
   (uv; torch cu130 wheels, transformers 5.22.2, uv cache under
   `zig/pkg/inference/.zig-cache/memorilla-uv`).
3. Trainer changes: encoder width 512 (pre-projection) or 768, no self-context,
   dual layer chosen among 24 layers (start at 16), reader output width =
   decoder hidden (2560 for E4B), record format unchanged, decoder prompt via
   the Gemma chat template with the system text in the first user turn.
4. Decoder first target: Gemma 4 E4B (local QAT for serving probes; BF16 HF for
   training). 12B after the recipe holds.

## 4. Step 2 design (trainer `scripts/memorilla/gemma_memory.py`)

- Features: EmbeddingGemma 2 `last_hidden_state` (512, after the final norm,
  before the 768 projection) plus `hidden_states[16]`, every document token row,
  L2-normalized, feature channel, concatenated [final rows; tap rows]; no
  self-context (bidirectional encoder); question query = mean of the final rows
  at width 512. LoRA rank 8 on q/v.
- Reader: `MemoryModule` with d 512, 8 heads, 2 blocks, output 2560; fresh
  init; slots default 24 (the decoder is not trained on a 16-token frame, so
  the record can carry the full site name; 16/24/32 selectable).
- Losses: the copy17 lexical recipe against the Gemma 4 embedding table, copy
  pointer and gate losses (gate weight 3).
- Decoding: contiguous runs, snap all, word completion, then the decoder reads
  the record as plain text through the Gemma chat template (single user turn:
  system text, `Memory<record>Memory`, question), greedy, 24 new tokens.
- Evaluation: the same dev split and fresh-challenge generator as copy17 so the
  numbers compare directly (target: copy17's 96.7% on the wide challenge).

## 5. Summarizing reader (decided 2026-11-12 23:50Z: soft slots through the frozen decoder, full data)

Why: a text-token memory cannot restate a passage (Stage 1 of Memorilla's
recipe maps a ~150-token passage to 16 slots), so passage-level memory needs
soft slots trained through the frozen decoder. Exact strings stay exact
through the copy head.

Data: `memorilla/Memorilla-Data` (Hub, public, 9.5 GB parquet, columns
collection_id / question / answer / documents): Stage 1 `enwiki` (~2M
passages, "Reconstruct the information you have in memory."), Stage 2
mixture of ten QA/summarisation configs (1.34M), Stage 3 benchmarks. Mirrored
to `plan-memorilla-native-memory/.benchmark-assets/memorilla/data/memorilla-data`.

Design (`scripts/memorilla/gemma_soft_memory.py`):
- Encoder: frozen EmbeddingGemma 2 per-token states (final norm + layer-16
  tap, 512 wide), computed on the fly; at most 16 documents per example
  (selected by pooled cosine to the question), 256 tokens each, 4096 rows.
- Reader: upstream MemoryModule d 512 -> 2560, K = 24 slots: 16 soft slots
  trained only through the decoder, 8 copy slots with the copy head
  (pointer + gate) supervised when the answer appears verbatim in a document.
- Decoder: frozen Gemma 4 E4B, memory rows injected as input embeddings at K
  placeholder positions, answer-token cross-entropy, gradient checkpointing,
  BF16 autocast, FP32 trainable weights. Recipe as upstream: AdamW wd 0.01,
  lr 3e-4, warmup + cosine to 10%, clip 1.0, effective batch 128, one epoch
  per stage.
- Inference: copy slots with gate >= 0.5 snap to tokens (contiguous runs);
  the rest stay soft. Serving later needs the Gemma embedding-row injection
  path in Zig (multimodal prefill route), not the plain-text prompt.
- Stages: stage1 (enwiki) -> stage2 (mixture) -> depot fine-tune as the
  Stage-3 analog (replaces the from-scratch depot run, whose slow start is
  what Stages 1-2 remove).

Cost estimate (to be replaced by smoke measurements): the 8B decoder forward
and backward per example dominates; Stage 1 at 2M examples is multiple days on
one GB10, Stage 2 about two thirds of that. Checkpoints every 1000 steps and
periodic validation allow stopping early.

### Step 2 result: from-scratch depot run (2026-11-13)

`pair-tap16-slots24-2048` (tap 16, 24 slots, 2048 steps, 2.2 s/step, 75 min):
dev 16 -> 17 -> 17 -> 16 -> 23 -> 37 -> 46 -> 50 -> 53 of 64 at steps
0..2048 (codes 31/32, names 6/16 at the end). Still rising steeply when the
cosine schedule ended; the reader learned the record format first and the
question-to-document binding only after ~1000 steps, as expected without a
pretrained reader. Not continued: the summarizing reader's Stage 1/2 replace
this from-scratch start, and the depot corpus becomes its Stage-3 fine-tune.
(`gemma_memory.py --resume` requires an identical protocol, so a longer run
would be a fresh run or needs an `--init` flag.)

### 5.1 Keeping restatement through Stage 2 (decided 2026-11-13)

Stanford's Stage 2 mixture (squad_v2, drop, coqa, pubmedqa, quail, pwc,
cnn_dailymail, samsum, dialogsum, msmarco) contains no enwiki restatement,
and their released checkpoints show the cost: restatement ROUGE-L 0.237
(stage1) -> 0.166 (stage2) -> 0.068 (stage3), while QA rises. Our goal is one
reader that both restates and answers, so Stage 2 deviates from their preset
by replaying Stage 1 data: launch with
`--datasets squad_v2,drop,coqa,pubmedqa,quail,pwc,cnn_dailymail,samsum,dialogsum,msmarco,enwiki:200000`
(roughly 13% restatement in the mixture; the cap is the tuning knob) and track
both the enwiki validation loss and the QA validation losses at every
evaluation. The depot fine-tune (Stage 3 analog) gets the same treatment: a
small replay of enwiki and Stage 2 QA alongside the depot corpus. If one
reader still cannot hold both, the fallback is the Qwen arrangement: keep the
Stage 1 checkpoint as a separate restatement mode.

## 6. Changes suggested by the Memorilla paper (arXiv 2610.21375v3, read 2026-11-13)

Paper facts that bear on our design:
- Their reader reads ONE pooled vector per chunk (documents chunked: TriviaQA
  sentence-greedy at 128 tokens, NarrativeQA paragraphs, FactKG one triple per
  chunk), stored once (5 KB per document) and reused; reader cost is flat from
  1 to 512 documents (2 ms), end to end 0.74 s on an H100. This is what lets
  them compress whole books (NarrativeQA, >4,000x).
- Architecture ablation (Table 13): query-conditioning the slots before they
  read is the key; a hard cosine top-16 selection reaches 33.86 vs 44.04 on
  PMv2. K=128 at training does not beat K=16. A larger encoder of the same
  family barely matters (4B vs 8B).
- Limitations: loses fine-grained factual details; encoder never optimized for
  compression; freezing both backbones keeps the document store portable.
- Section 5: "who"/"which" NarrativeQA questions favor RAG, "why"/"how" favor
  memory; Figure 5 shows memory OR RAG beats either alone (a hybrid oracle).
- Stage 3 recipe: lr 1e-4, warmup 0.1, max decoder length 2048, batch 64, up
  to 5 epochs, validation every quarter epoch; per-benchmark checkpoint
  selection only for PV4/PMv2. Generation limits: 64 tokens for QA, 512 for
  EnWiki reconstruction. Reader dropout 0.1, Xavier slot init.
- Sanity checks they use: Gaussian-noise documents (FactKG -5.93) and a
  decoder LoRA at matched parameters as a baseline.

What to change:
1. Dual-stream reader (before Stage 2): soft slots attend over pooled chunk
   vectors of the WHOLE collection (mean of the 512-wide final-norm states per
   chunk, cacheable, encoder frozen so the store stays portable); copy slots
   attend over per-token rows of the top few chunks only (computed at query
   time, encoder LoRA allowed there). Today the Gemma reader reads per-token
   rows of at most 16 documents x 256 tokens and picks those 16 by cosine,
   which is the hard top-k the paper's ablation found weak, and truncates long
   documents. Implementation: one key set = [pooled rows + type embedding;
   token rows + type embedding] with a per-slot mask (soft slots: pooled rows,
   copy slots: token rows, or both), initialized from the Stage 1 checkpoint.
2. Chunk documents instead of truncating them (paper's per-benchmark rules).
3. Stage 3 = their eight benchmark training splits (in Memorilla-Data) plus
   our depot corpus, with their Stage 3 hyperparameters, so results are
   comparable to their Table 11.
4. Evaluate with their protocol and metrics, including the NarrativeQA
   question-type breakdown (the direct test of the copy slots), closed-book /
   RAG-k / full-context baselines with the same decoder, document tokens per
   query, the noise test, and EnWiki reconstruction at 512 new tokens (our
   restatement numbers so far were capped at 160 and are underestimates).
5. Small deltas: reader dropout 0.1 (ours 0); keep 24 slots (16 + 8).
6. Later: the paper's continual-learning setup (memory trained with GRPO on
   agent trajectories, K=8) is a natural fit for agent memory in Antfly.

## 7. Gemmarilla code: pooled store, data parallelism, Stage 3, evaluation, handoff (2026-12-02/03)

Written and CPU-tested on the workstation so the H100 machines only run GPU
work. Phase 0 (store, data parallelism) landed 2026-12-02; the second pass
(2026-12-03) added `--recipe stage3`, the personalization recipes, checkpoint
retention, the evaluation arms with scoring and the soundness verdict, and the
Zig handoff export. Decisions recorded with it: the overlong document is
truncated and listed (default kept); the full precompute runs on the 2-GPU VM
unless the step-5 projection puts it over 12 h there.

### 7.1 What exists

Files (`zig/pkg/inference/scripts/memorilla/`): `gemma_soft_memory.py`
(trainer, recipes, store and projection subcommands), `gemma_vector_store.py`
(official embedding, store writer/reader, reference vectors),
`gemma_soft_eval.py` (evaluation arms, scoring, epoch selection, handoff),
`tiny_gemma_fixtures.py` and `conftest.py` (tiny random-weight models built
from the local configs and tokenizers, tiny Memorilla-Data splits including
the eight benchmarks), tests `test_gemma_soft_memory.py`,
`test_gemma_vector_store.py`, `test_gemma_soft_distributed.py` (torchrun/gloo
on the CPU), `test_gemma_soft_eval.py` (Stage 3 to handoff on the CPU) and
`test_gemma_soft_memory_gpu.py` (skipped below two GPUs).

Trainer flags:
- `--device cuda|cpu` (default cuda; under torchrun rank `r` uses
  `cuda:$LOCAL_RANK`; cpu is FP32 with gloo, used by the tests). GPU math is
  unchanged: BF16 autocast, BF16 frozen models, FP32 trainables.
- `--effective-batch` (default 128; 64 for Stage 3) with `--batch` = the
  per-rank micro-batch; `--accum` is derived (`micro x accum x world =
  effective`) or checked, and a bad combination is an error.
- `--reader-streams pooled` with `--vector-store DIR`: the reader's keys are
  the stored document vectors of the row's collection (every document,
  original order, no cap; NarrativeQA rows read ~1,575 keys) and its query is
  the row's stored question vector, as upstream's collator does
  (`store.documents(collection_id)`, `store.question(row)`); FP16 values are
  read exactly as FP32. Reader input width 768, no encoder loaded, chunking
  forced to `none`, defaults 16 soft slots and 0 copy slots (copy slots are an
  error), no copy head or stream-type embedding in the optimizer.
  `--recipe stage2-replay-pooled` (or `--recipe stage2-replay
  --reader-streams pooled`) is the pooled replay preset: the ten Stage 2
  configs + enwiki:200000, chunking none, reader dropout 0.1.
- `--recipe stage3`, `--recipe personalization-pv4|pmv2` (section 7.6) and
  the flags they set when not given: `--epochs`, `--lr`, `--warmup-ratio`
  (a fraction of the run's optimizer steps; overrides `--warmup-steps`),
  `--effective-batch`, `--max-tokens`, `--max-answer-tokens`,
  `--eval-every-epochs` (validation every fraction of an epoch; `--eval-every`
  0 turns step-based validation off) and `--validation-slice 0` (every
  validation row).
- `--keep-checkpoints` (default 3) and `--save-every`: retention, section 7.2.
- `--deterministic`: deterministic kernels where they exist (equivalence
  runs; recorded under `distributed`, not part of the training math).
- `MEMORILLA_ASSET_ROOT`: every default path moves below it:
  `models/embeddinggemma2`, `models/gemma-4-e4b-it`, `upstream`,
  `data/memorilla-data`, `vectors/embeddinggemma2-768` and the choice scorer
  `models/qwen3-embedding-4b`. Explicit flags win.

Subcommands of `gemma_soft_memory.py`: `train`, `eval`, `probe`,
`precompute`, `verify-store`, `subset` (seeded small parquet copies for
probes), `reference-vectors`, `compare-vectors`, `compare-runs` (training
equivalence of two run directories), `choose-batch` (probe selection) and
`project-time` (stage wall-clock from measured runs, plus the full
precompute's and the evaluation's hours).
`gemma_soft_eval.py`: `generate`, `score`, `select-epochs`, `export`,
`project`.

### 7.2 Data parallelism (torchrun)

- Every rank loads the frozen decoder (BF16 on GPU, FP32 on CPU); only the
  precompute job loads the encoder. The trainable reader (plus copy head and
  stream-type rows when present) is synchronized by one FP32 all-reduce (sum)
  of the gradients after accumulation (`manual-fp32-all-reduce-sum-after-accumulation-v1`);
  all ranks then clip and step identically. Parameters are broadcast from
  rank 0 after init/resume and checked by checksum at every checkpoint.
- Every rank walks the single-GPU epoch order (`mixture_order`, unchanged).
  A global step is the next `effective` usable examples from the cursor
  (a prompt that does not fit `--max-tokens` is skipped, decided by a cheap
  sound bound and tokenized only near the limit); rank `r` takes the
  contiguous slice `[r x micro x accum, (r+1) x micro x accum)` cut into
  micro-batches of `micro`, so with the single-GPU micro-batch every
  micro-batch holds exactly the single-GPU examples. The cursor counts
  global examples. A short final step leaves the last ranks short or idle.
- Loss normalization. Before: each micro-batch's loss was its mean token CE,
  backpropagated as `loss / accum` (the mean of per-micro-batch means, as
  upstream's Lightning loop). Now (`loss_normalization` in protocol.json):
  the token CE is SUMMED over the labeled tokens of every rank and
  micro-batch and divided by the global labeled-token count, which is
  all-reduced before the forward passes; the logged `ce` is that global
  token mean. Copy-slot pointer and gate losses (not used by pooled runs) are
  per-micro-batch means weighted by cases over the global cases. This
  changes the single-GPU math, so the abandoned local Stage 1 run can no
  longer `--resume` (its protocol lacks the new entries).
- Reader dropout (0.1): with dropout on, each example is read alone,
  unpadded, under its own RNG seeded by `sha256(seed, epoch position)`
  (`fork_rng`; the global RNG is untouched), so masks depend on the example,
  not on world size or micro-batch, and the pinned upstream reader is not
  edited. Cost: B small reader calls per micro-batch instead of one.
- Only rank 0 writes protocol.json, result.json, resume.pt, candidates and
  logs. protocol.json records `distributed` (world size, per-rank micro-batch
  and accumulation, slice rule, gradient sync, deterministic kernels), and
  resume ignores it together with `batch`, `gradient_accumulation` and
  `vector_store_path`; `effective_batch`, the loss normalization and the
  store's identity (manifest digests) must match. A run resumes on another
  GPU count with the same effective batch (tested 2 -> 1 processes).
- SIGTERM: a handler sets a flag that every rank all-reduces (MAX) before
  every micro-batch slot of a step (each rank walks all `accum` slots, empty
  ones included, so the collective counts always match) and before every
  validation batch. A signal on any rank therefore stops all of them within
  one micro-batch: the step in progress is abandoned before its optimizer
  step (gradients dropped, cursor not advanced), rank 0 saves the last
  completed step, all ranks pass a barrier and exit 143 (`result.json`
  `stopped`). An evaluation that was due or interrupted is recorded as
  `pending_evaluation` and runs first after `--resume`. The worst-case delay
  is one micro-batch plus one checkpoint write (a pooled reader with AdamW
  state is ~230 MB). Measure this on the target volume against torchrun's
  30 s grace. Initial validation also participates in signal checks. A stop there or
  before the first update saves step zero. A kill during model loading can
  still leave no checkpoint. Resume only when `resume.pt` exists.
- Checkpoints: every `--save-every` steps, every epoch end and the final
  step write `checkpoints/step-NNNNNNN.pt` atomically (`.partial`, fsync,
  rename), then `resume.pt` is swapped atomically to a hard link of it (a
  durable copy where links are unsupported), so a kill mid-save never leaves
  a torn `resume.pt`. Retention keeps the last `--keep-checkpoints` (3) plus
  every epoch end and the final step (`protected_checkpoints`,
  `retained_checkpoints` in result.json); each epoch also writes an
  `epoch-NN/` candidate directory (upstream naming, 0-based).
- Validation is distributed: each rank scores a contiguous share of each
  split's leading `--validation-slice` rows (0: every row) and the (CE sum,
  tokens, rows) are all-reduced, so no rank waits on another and nothing can
  deadlock.
- The lexical-target projection rescale now reads a fixed 4 rows of the
  epoch order (not `--batch` rows), so it does not depend on the micro-batch.

CPU equivalence (tiny real `Gemma4ForConditionalGeneration`, pooled streams,
dropout 0.1, 8 steps of 8 examples, `test_gemma_soft_distributed.py`): 1
process (micro 2, accumulation 4) vs 2 gloo processes (micro 2,
accumulation 2): identical examples and cursors, losses equal to 1e-6 for
the first three steps, max loss difference 2.9e-5, validation difference
1e-5, reader weights 1.4e-5 norm-relative after 8 steps. That is the FP32
noise floor of this problem: two single-process runs that differ only in the
CPU thread count differ by 2.2e-5 (loss) and 8.1e-6 (weights), because AdamW
turns summation-order rounding into lr-sized steps where gradients are near
zero (after one step the weights agree to 5e-9). The tests use 1e-4. A
SIGTERM on rank 1 alone stops both ranks at the same step; resuming that run
on ONE process reproduces the uninterrupted run within the same tolerance.

### 7.3 The pooled vector: Antfly's EmbeddingGemma 2 embedding

Read from `zig/pkg/inference/src/{architectures,models}/embedding_gemma2.zig`,
`pipelines/embedding_gemma2.zig`, `pipelines/embedding.zig`,
`server/model_manager.zig` and the `/embeddings` OpenAPI text:
- Text: the official task prompt concatenated without separator:
  `"title: none | text: " + document` (RETRIEVAL_DOCUMENT) and
  `"task: search result | query: " + question` (RETRIEVAL_QUERY). Documents
  are embedded verbatim (upstream embeds `str(doc)`), questions as
  `str(question).strip()` (upstream's rule).
- Tokens (corrected 2026-12-03 by the Antfly CPU check,
  `phase0-local/antfly-cpu/`): Antfly tokenizes Gemma models with
  SentencePiece over `tokenizer.model`, not HF `tokenizer.json`
  (`server/model_manager.zig` `tokenizerGemmaCompat` /
  `tokenizerKindWithArtifacts`, taken whenever the model directory's path
  contains "gemma", which every normal install path does). Its 6,410
  user-defined pieces (HTML tags such as `<b>` and `</td>`, runs of spaces,
  tabs and newlines) match whole, where tokenizer.json splits them; the
  model's normalization is otherwise identity (spaces become U+2581, no dummy
  prefix, byte fallback). The ids are BOS + `encode(prompt + text)` + EOS
  (`AntflyTokenizer`, kind `sentencepiece-tokenizer.model-bos-encode-eos-v1`),
  and the precompute, `reference-vectors` and every test path use them
  (sentencepiece 0.2.3). The limit is `min(max_position_embeddings, 8192)` =
  8192 tokens INCLUDING prompt, BOS and EOS, and Antfly REJECTS longer input
  (`reject_truncation` and `strict_max_length` are set for embedding_gemma2;
  OpenAPI: "Overflow is rejected without truncation"). Texts containing
  `<|image|>`, `<|audio|>` or `<|video|>` are rejected on CUDA (none occur
  in Memorilla-Data).
- Vector: masked mean over the attention mask (prompt, BOS and EOS included)
  of the final RMS-normalized 512-wide states, then the bias-free 512->768
  `embedding_projection`, then L2 normalization; all 768 dimensions kept
  (Matryoshka truncation not applied). Stored as little-endian FP16.

HF vs Antfly differences found: (0) the tokenization above (HF
`tokenizer.json` moved 9 of 101 reference documents, screenplay-style
NarrativeQA texts, to cosines down to 0.958 against Antfly). (1)
HF/sentence-transformers projects every token to 768 and then means; Antfly
means first (identical in exact arithmetic, the store follows Antfly). (2)
HF has no effective length limit
(tokenizer `model_max_length` 1e30, RoPE domain 262,144) where Antfly rejects
above 8192 tokens. (3) In BF16, HF multiplies token embeddings by sqrt(512)
rounded to BF16 (22.625) where Antfly's native path uses the F32 value
(22.627); the reference check decides whether the GPU store is close enough.
Overlong policy (a user decision, default `--overlong truncate`): the store
needs a vector for every document, so a document over the limit is
truncated (BOS + the first 8190 SentencePiece tokens + EOS) and listed in
the split manifest's `overlong` (questions in `overlong_questions`);
`--overlong error` refuses instead. Antfly would reject it at index time.
Counted with SentencePiece (`phase0-local/overlong-sentencepiece.json`):
every document (first row of each collection) and question over 4,000 UTF-8
bytes was tokenized (313 documents, no question); since this
SentencePiece model emits at most one token per UTF-8 byte, nothing shorter
can reach 8192. Memorilla-Data has exactly one overlong input, the same as
under tokenizer.json: enwiki train row 1,175,920 (collection 9,235,200,
document 0), 15,699 characters, 15,418 tokens. The longest document
(narrativeqa train row 18,238, 170,296 characters) is 5,635 tokens (5,762
with tokenizer.json); no question comes near the limit.

Local EmbeddingGemma 2 weights: `model.safetensors` sha256
`197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79` matches
the pinned revision `914f7f89142e33e77833254d9c9b90c3cef7303b`.

### 7.4 Store format and size

`<store>/<config>/<split>/`: one unit per parquet row group;
`units/uNNNNN.documents.f16` (FP16 [n, 768]: the documents of the
collections first seen in that row group, collection after collection, each
collection's documents in order; collections shared by rows are stored
once, as upstream), `units/uNNNNN.questions.f16` (FP16 [rows, 768], one per
row; identical question texts embedded once), `units/uNNNNN.collections.i64`
(int64 [c, 2] collection id, document count) and `units/uNNNNN.json` (the
completion marker, written last, with sha256 of the unit files and its
throughput). Finalize writes `collections.i64` (int64 [C, 4]: collection id
ascending, unit, start, count), `row_collection.i32` (int32 [R]: row ->
collection position) and `manifest.json` (counts, shapes, dtypes, sha256 of
every file, encoder weights' sha256, the tokenizer (`tokenizer`: kind and
sha256 of `tokenizer.model`), prompts, pooling and overlong rules);
`store.json` at the root lists the finalized splits with their manifest
sha256 and the tokenizer. Unit markers record the tokenizer too. Reading a
split (`VectorStore`, so the trainer, evaluation and `compare-vectors
--store`), `verify-store` (also against the encoder's `tokenizer.model`),
the trainer (against `--encoder`'s `tokenizer.model` when present), resuming
a unit and finalizing all refuse a store built with another tokenizer; the
store recipe is now `...-sentencepiece-...-v2` and protocol.json's
`vector_store` entry carries the tokenizer. `compare-vectors` records the
reference's tokenizer and refuses to compare a store with a reference
tokenized another way. Random access from `(config, split, row)`:
`row_collection[row]` ->
`(unit, start, count)` -> a memory-mapped slice of the unit's documents
file; the question is row `row - unit.row_start` of the unit's questions
file. All files are little-endian raw arrays.

Precompute: units are processed in contiguous, cost-balanced ranges per
torchrun rank (cost = the row group's uncompressed document bytes scaled to
the rows it owns), resumable per unit marker, deterministic (length-bucketed
batches inside fixed 65,536-document chunks; a 2-process CPU run writes
byte-identical files to a 1-process run), logged per unit with docs/s and
tokens/s and an ETA per rank. `verify-store` re-hashes every file.

Targets (`precompute --recipes all`, the union of stage1, stage2-replay,
stage3 and eval; `lamp4`, `lamp7` and `pubmedqa` have no validation split),
from the parquet files (`--plan-only --count-documents`,
`.benchmark-results/memorilla/gemma-soft/phase0-local/store-plan.jsonl`):

| config | splits | rows | collections | documents |
|---|---|---:|---:|---:|
| enwiki | train, validation | 1,989,826 | 1,989,826 | 3,448,200 |
| squad_v2 | train, validation | 92,749 | 92,749 | 162,449 |
| drop | train, validation | 86,935 | 86,935 | 232,287 |
| coqa | train, validation | 116,630 | 116,630 | 401,071 |
| pubmedqa | train, test | 1,000 | 1,000 | 3,888 |
| quail | train, validation | 12,410 | 12,410 | 51,804 |
| pwc | train, validation | 259,705 | 259,705 | 1,180,232 |
| cnn_dailymail | train, validation | 300,481 | 300,481 | 2,813,666 |
| samsum | train, validation | 15,549 | 15,549 | 23,370 |
| dialogsum | train, validation | 12,960 | 12,960 | 22,781 |
| msmarco | train, validation | 559,708 | 559,708 | 5,882,909 |
| triviaqa | train, validation, test | 156,328 | 156,328 | 25,964,544 |
| narrativeqa | train, validation, test | 46,765 | 1,572 | 2,368,689 |
| factkg | train, validation, test | 108,674 | 108,674 | 14,450,943 |
| pv4 | train, validation, test | 21,050 | 268 | 53,600 |
| pmv2 | train, validation, test | 25,580 | 1,733 | 198,961 |
| lamp4 | train, test | 14,452 | 14,452 | 3,987,706 |
| lamp7 | train, test | 11,937 | 11,937 | 211,870 |
| total (41 splits) | | 3,832,739 | 3,742,917 | 61,458,970 |

61,458,970 document vectors + 3,832,739 question vectors = 65,291,709
vectors x 1,536 bytes = 100.3 GB (93.4 GiB), which confirms the plan's 65.3M
/ ~100 GB (the 65.3M counts questions too; per-collection documents equal
upstream's Qwen store index exactly). Estimated encoder input with
SentencePiece ids: ~4.02 B document tokens including prompt, BOS and EOS
(mean ~65 per document; a seeded 3,000-document and 3,000-question sample
per split, `phase0-local/token-estimate-sentencepiece.json`; tokenizer.json
counts 0.09% more), plus ~0.09 B question tokens; 8-GPU hours = tokens / (8
x measured tokens/s per GPU).

### 7.5 Reference vectors (Phase 0 check against Antfly, cosine > 0.999)

`reference-vectors` selects (seed 20261202) 100 documents and 50 questions
from twelve config/splits (enwiki, squad_v2, cnn_dailymail, msmarco, pwc and
coqa validation; triviaqa, narrativeqa, factkg, pmv2, pv4 and lamp4 test),
bucketing documents short (< 300 characters), medium and long (>= 2,000),
plus every document over 12,000 characters in narrativeqa/enwiki train (the
overlong 15,699-character enwiki passage and the 170,296-character
narrativeqa document, which fits). It writes `cases.jsonl` (config, split, row, collection id,
document index, exact text, prompt, task type, tokens, `antfly_expected`
vector|reject), `vectors.f32` (little-endian F32 [N, 768], case order) and
`manifest.json`. `compare-vectors` reports cosine min/mean/worst and
passes above 0.999; the other side is a vectors file (`--other`), the
store's own rows (`--store`) or an Antfly endpoint (`--antfly-url
http://HOST:PORT/ai/v1 --model NAME`: `POST /embeddings` with `task_type`,
`dimensions 768`, `error_policy per_item`; rejected items count as expected
for the overlong cases). No Antfly server was started or called here.

Computed on the workstation (CPU, FP32, the pinned local weights): the
first set, `phase0-local/reference-vectors/` (tokenizer.json; superseded,
kept), has 152 cases: 102 documents (32 short, 59 medium, 9 long, 2 long
candidates; ten configs) and 50 questions (5 per source; 14 to 119 tokens),
1 overlong (the enwiki passage; `antfly_expected: reject`), manifest
`encoder.matches_pinned_weights: true`; on 24 cases HF's own order (project
every token, then mean) agreed to cosine 0.9999998. The current set,
`.benchmark-results/memorilla/gemma-soft/phase0-local/reference-vectors-sentencepiece/`,
holds the same 152 cases (`--from-cases`, same order) with SentencePiece ids
(manifest `tokenizer.kind` sentencepiece, recipe v2; 14 vectors changed).

Against stock Antfly's own output (the CPU check's "gemma path" run,
`antfly-cpu/compare/other-vectors.f32`; `compare-vectors --reference
reference-vectors-sentencepiece --other ...`, report in
`reference-vectors-sentencepiece/compare-antfly-cpu/`):

| set | compared | min cosine | mean cosine | rejected (expected) | pass |
|---|---:|---:|---:|---:|---|
| tokenizer.json reference (before) | 151 | 0.9584405 | 0.9990675 | 1 | no (9 documents < 0.999) |
| SentencePiece reference (now) | 151 | 0.999999999907 | 0.999999999999 | 1 | yes |

Worst five now (float64 cosine): 0.999999999907 (narrativeqa document,
5,635 tokens), then 0.999999999997 (factkg, triviaqa and squad_v2
documents) and 0.999999999998 (enwiki document). The overlong enwiki case
(15,418 tokens) is rejected by Antfly with INPUT_TOO_LONG, as expected.
`fetch_antfly` now records a failed HTTP batch (status, body) for its rows
and continues with the other batches.

### 7.6 Stage 3 and the personalization recipes

`--recipe stage3` mirrors the pinned upstream `configs/stage3_multitask.yaml`
(its sha256 and values are copied into protocol.json `upstream_recipe`): the
train splits of pv4, pmv2, factkg, triviaqa, narrativeqa, pubmedqa, lamp4 and
lamp7 (314,941 rows), lr 1e-4, warmup 10% of the optimizer steps, effective
batch 64 (2 x 8 x 4 upstream), decoder length 2048, five epochs, validation
every quarter epoch on the whole validation splits, reader dropout 0.1, AdamW
(weight decay 0.01), clip 1.0, cosine to 10%, `--init` = the Stage 2
candidate. Like upstream `train.py`, training uses the helpful system prompt
and no suffix for every dataset; the benchmark prompts and generation limits
apply at evaluation (section 7.7). No depot data. Each epoch draws a new
seeded order (`epoch_seed`), so 5 epochs = 1,749,705 examples, 27,340 steps
at 64.

`--recipe personalization-pv4` / `personalization-pmv2` mirror
`configs/personalization_pv4.yaml` / `_pmv2.yaml`: PV4 or PMv2 alone, five
epochs, lr 1e-4, warmup 10%, effective batch 16 (upstream 2 x 2 x 4), length
2048, validation once per epoch, `--init $RUNS/stage3/epoch-04` (the last
Stage 3 epoch, upstream's `init_memory`).

Deviations from upstream (also listed in protocol.json `deviations`):
1. Decoder Gemma 4 E4B, frozen (upstream Qwen3-8B); reader 768 -> 2560.
2. Document and question vectors: the official EmbeddingGemma 2 768-wide
   embeddings with task prompts (upstream Qwen3-Embedding-4B, no prompt).
3. enwiki replay (section 5.1): 35,000 rows per epoch (10.0% of the rows), a
   fresh seeded sample each epoch, plus enwiki validation in every
   evaluation. Upstream has no replay.
4. Memory placeholder: Gemma 4's `<|image|>` soft token (258880) with the pad
   token's per-layer input, rows injected in the scaled embedding space
   (upstream adds a `<|memory|>` token).
5. Labels: the answer tokens and the closing `<turn|>` (upstream labels every
   token after the prompt, including the template's trailing newline).
6. Length: an example whose prompt alone exceeds 2048 tokens is skipped
   (upstream right-truncates it, and it then carries no labels); answers are
   cut at 2048 tokens exactly like upstream's right truncation.
7. Loss: token cross-entropy summed over the optimizer step's labeled tokens
   on every rank, divided by their all-reduced count (upstream: the mean of
   per-micro-batch means, DDP-averaged); validation is likewise a global
   token mean.
8. Data order: a seeded deterministic mixture with a row-group-local
   shuffle, a new order each epoch (upstream: the DataLoader's global
   shuffle each epoch).
9. Learning rate: linear warmup from 1/ramp (upstream `LinearLR` from 1e-8),
   then the same cosine decay to 10%.
10. Precision: FP32 reader weights under BF16 autocast (upstream casts the
    memory module to BF16 under `bf16-mixed`).
11. Validation runs at the first step boundary after each quarter epoch
    (Lightning validates at quarter-epoch batch counts).
12. Epoch checkpoints are `epoch-NN/` candidate directories with
    `reader.safetensors` (upstream `epoch-NN/memory.pt`).

Epoch selection (`gemma_soft_eval.py select-epochs`): for every benchmark
with a validation split (pv4, pmv2, factkg, triviaqa, narrativeqa) the epoch
whose soft arm scores best on that split's primary metric (accuracy for
PMv2, PV4 and FactKG, exact match for TriviaQA, ROUGE-L for NarrativeQA),
ties to the earlier epoch, which is upstream's documented rule ("pick the
epoch per benchmark on its validation split where one exists"). PV4 and
PMv2 choose among their personalization run's epochs the same way. Upstream
states no rule for benchmarks without a validation split (pubmedqa, lamp4,
lamp7); its only fixed choice is the last epoch (`epoch-04`), which the
personalization configs start from, so those three use the last Stage 3
epoch. The restatement row also reads the last Stage 3 epoch.

### 7.7 Evaluation arms, scoring and the soundness verdict

`gemma_soft_eval.py generate` (greedy, batched on the GPU with left padding
and a KV cache, `logits_to_keep=1`; under torchrun each rank takes a
contiguous share of the rows and appends to its own
`rows.rank-RR-of-WW.jsonl`, resumable by row name) runs, with the frozen
Gemma 4 E4B and the pinned upstream `memorilla.benchmarks` prompts and limits:
- `closed-book`: upstream `evaluate_baselines.py` without documents (the
  benchmark's `BaselineProtocol` system prompt, suffix and budget);
- `rag-5`: the same prompt with the top 5 chunks (Memorilla-Data's documents:
  the paper's chunks) in the user turn, most similar first, ranked by cosine
  of the stored EmbeddingGemma 2 vectors to the row's stored question vector
  (upstream ranks with its Qwen vectors), front-truncated to 32,768 - budget
  - 32 tokens as upstream;
- `soft`: upstream `evaluate.py`: the benchmark's Memorilla system prompt
  with the 16 reader rows, its suffix, `max_length` (right truncation as
  upstream's collator) and budget; the reader is the benchmark's entry in
  `selection.json` (`--selection`) or `--candidate`;
- `soft-noise`: `soft` with every stored document vector replaced by
  per-row seeded Gaussian noise of the same norm (the FactKG noise test).
Test splits are the full ones (`--require-full` checks the counts against the
data: TriviaQA 500, PubMedQA 100, NarrativeQA 10,557, FactKG 9,041, PMv2
5,000, PV4 4,237, LaMP-4 1,925, LaMP-7 1,500). Restatement is
`--benchmarks enwiki --arms soft`: 512 seeded enwiki validation rows
(seed 23), 512 new tokens, ROUGE-L; it runs after every stage.

`gemma_soft_eval.py score` merges the shards and scores through
`qwen_hybrid_eval.score_arm` with the pinned upstream `memorilla.metrics`
(choice scoring of PMv2, PV4 and FactKG with Qwen3-Embedding-4B, the same
`paper-choice-embed` rule and table format; polarity for PubMedQA; exact match
for TriviaQA; generation metrics otherwise; METEOR only when NLTK's data is
present, never downloaded), writes per-row primary scores
(`per_row.jsonl`), paired bootstrap 95% intervals (`paired_bootstrap_ci`,
10,000 resamples, seed 23) for soft - closed-book, soft - RAG-5 and
soft-noise - soft, NarrativeQA question types (who, which, what, why, how,
where, when) and, with `--report-doc-tokens`, document tokens per query
(collection tokens, the 16 memory rows, RAG-5 prompt tokens). Each benchmark
gets `result.json` and `result.md`; the root gets a summary `result.json` /
`result.md` with the noise test, restatement and the pre-registered verdict:
sound when soft beats closed-book with a CI lower bound above 0 on TriviaQA,
NarrativeQA and FactKG and soft is not significantly below closed-book (CI
upper bound >= 0) on any benchmark (`incomplete` until all eight are scored).

Rank 0 alone writes each target's generation.json. Each shard row records
the generation settings' digest, including selected indices, store manifest,
decoder identity, budget and reader weights. Rerun an interrupted generation
with the same arguments, optionally changing the number of ranks. A different
reader or protocol needs a fresh directory. Start fresh for outputs predating
these digests. Scoring checks row identities, duplicate rows, full split sizes
and paired coverage. A sample or a shortened generation budget cannot earn a
soundness verdict. Strict final scoring also requires the noise arm and the
fixed 512-row EnWiki sample. A missing job stops the launch sequence.

### 7.8 Handoff export

`gemma_soft_eval.py export --stage3 RUN --selection selection.json` writes:
- `readers/<run>-epoch-NN/reader.safetensors` (+ its candidate.json and
  protocol.json) for every selected Stage 3 epoch and the PV4/PMv2
  personalization readers;
- `protocol.json`: the Stage 3 protocol plus every recipe string (pooled-row
  rule, prompts of the store, chunking, placeholder, injection, prompt,
  labels), the benchmark prompts and the per-benchmark checkpoint choice;
- `prompts/<benchmark>.json` (`system`, `suffix`, `max_new_tokens`,
  `max_length`; the Zig `--set-prompt` file);
- `reference/<benchmark>/` for the first 40 test rows of each benchmark (320
  cases) in the Qwen `--soft-set` layout: `cases.json` (`{"cases": [{name,
  question, documents, offset, ...}]}` plus row, collection id, document ids,
  `memory_offset`, prompt ids, generated ids, answer, expected answer,
  reader), `vectors.f32` (the cases' document vectors, FP16-exact F32,
  case order), `questions.f32` (one row per case) and `memories.f32` (16 rows
  per case: the rows the decoder received);
- `candidate.json` with the sha256 of every file.
The CPU test checks the digests and that the exported memory rows equal the
selected reader's output for the stored vectors.

### 7.9 Commands for the 2-GPU VM, in order

Assumed layout: `export MEMORILLA_ASSET_ROOT=/data/memorilla` holding
`models/embeddinggemma2` (pinned revision), `models/gemma-4-e4b-it`,
`models/qwen3-embedding-4b` (choice scoring), `upstream` (pinned),
`data/memorilla-data` (the `data/` folder only) and an empty `vectors/`;
`RUNS=/data/runs/gemmarilla`; `S=zig/pkg/inference/scripts/memorilla`;
`PY="python -u"` from the uv venv (torch 2.9, transformers 5.22.2,
sentencepiece 0.2.3, pyarrow, safetensors, PyYAML, rouge-score 0.1.2, nltk
with its wordnet and punkt data, pytest). Copy the workstation's NEW
reference set
`.benchmark-results/memorilla/gemma-soft/phase0-local/reference-vectors-sentencepiece/`
(SentencePiece ids; not the older `reference-vectors/`) to
`$RUNS/phase0/reference-cpu/`.

Use Bash from the repository root with the venv activated. Keep the inner
`data/` folder, for example `$MEMORILLA_ASSET_ROOT/data/memorilla-data/data/enwiki/`.
The large upstream embeddings folder is unused. For the first run use a fresh
run root. Keep the asset and run paths consistent on both hosts.

```bash
set -euo pipefail
export MEMORILLA_ASSET_ROOT=/data/memorilla HF_HUB_OFFLINE=1
RUNS=/data/runs/gemmarilla
S=zig/pkg/inference/scripts/memorilla
PY="python -u"
E=$RUNS/phase0/equivalence
P=$RUNS/phase0/throughput
mkdir -p "$RUNS/phase0"
test -s "$RUNS/phase0/reference-cpu/manifest.json"
$PY $S/gemma_soft_memory.py precompute --recipes all --plan-only --require-full > "$RUNS/phase0/splits.jsonl"
python - "$RUNS/phase0" "$MEMORILLA_ASSET_ROOT" <<'CHECK'
import hashlib, json, sys
from pathlib import Path
phase, assets = map(Path, sys.argv[1:])
plan = json.loads((phase / "splits.jsonl").read_text().splitlines()[-1])
assert (plan["splits"], plan["rows"], plan["collections"]) == (41, 3832739, 3742917)
ref = phase / "reference-cpu"
manifest = json.loads((ref / "manifest.json").read_text())
assert manifest["cases"] == 152 and manifest["tokenizer"]["file"] == "tokenizer.model"
for name, entry in manifest["files"].items():
    assert hashlib.sha256((ref / name).read_bytes()).hexdigest() == entry["sha256"], name
encoder = assets / "models/embeddinggemma2"
assert hashlib.sha256((encoder / "tokenizer.model").read_bytes()).hexdigest() == manifest["tokenizer"]["sha256"]
with (encoder / "model.safetensors").open("rb") as weights:
    assert hashlib.file_digest(weights, "sha256").hexdigest() == manifest["encoder"]["weights_sha256"]["model.safetensors"]
for model in ("gemma-4-e4b-it", "qwen3-embedding-4b"):
    assert any((assets / "models" / model).glob("*.safetensors")), model
CHECK
```

1. CPU suite: the Gemma test files only (every test must pass; the GPU file
   skips without GPUs). The whole directory would also run
   `test_qwen_hybrid_eval.py`, one of whose tests fails on transformers 5.22
   independently of this work.
   ```
   CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python -m pytest -q -rs $S/test_gemma_soft_memory.py $S/test_gemma_vector_store.py $S/test_gemma_soft_distributed.py $S/test_gemma_soft_eval.py $S/test_gemma_memory.py $S/test_gemma_soft_memory_gpu.py
   ```
2. GPU equivalence (1 GPU vs 2 GPUs, real models, 8 steps of 128, dropout
   0.1; losses within 1e-3, reader weights within 1e-4 norm-relative):
   Run on a dedicated VM with devices 0 and 1 available. The pytest wrapper
   sets device visibility. Verify that the GPU test actually ran.

   ```bash
   python -c 'import torch; assert torch.cuda.device_count() >= 2'
   GEMMA_SOFT_GPU_EQUIVALENCE_DIR=$E python -m pytest -q -rs $S/test_gemma_soft_memory_gpu.py
   python -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["passed"] and r["steps"] == 8' "$E/equivalence.json"
   ```

   Equivalent plain commands for a fresh directory (choose one method):
   ```
   E=$RUNS/phase0/equivalence
   $PY $S/gemma_soft_memory.py subset --splits enwiki/train,enwiki/validation --train-rows 2048 --eval-rows 64 --output $E/data
   CUDA_VISIBLE_DEVICES=0 $PY $S/gemma_soft_memory.py precompute --data-root $E/data --vector-store $E/store --splits enwiki/train,enwiki/validation
   T="$S/gemma_soft_memory.py train --recipe stage1 --reader-streams pooled --reader-dropout 0.1 --data-root $E/data --vector-store $E/store --batch 8 --effective-batch 128 --max-steps 8 --eval-every 8 --save-every 8 --validation-slice 64 --skip-initial-eval --deterministic --allow-shared-gpu"
   CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node 1 $T --output $E/run-1gpu
   CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node 2 $T --output $E/run-2gpu
   $PY $S/gemma_soft_memory.py compare-runs $E/run-1gpu $E/run-2gpu --loss-tolerance 1e-3 --weight-tolerance 1e-4 --output $E/equivalence.json
   ```
3. Probe (fresh pooled reader, injected-memory round trip on one validation
   row; uses the equivalence store):
   `$PY $S/gemma_soft_memory.py probe --reader-streams pooled --data-root $E/data --vector-store $E/store --config enwiki --index 0 --output $RUNS/phase0/probe.json`
4. Reference-vector check of the VM's GPU path (BF16) against the
   workstation's CPU FP32 SentencePiece vectors (copied from
   `reference-vectors-sentencepiece/`; those already match stock Antfly's CPU
   output to cosine 0.9999999999):
   ```
   $PY $S/gemma_soft_memory.py reference-vectors --from-cases $RUNS/phase0/reference-cpu --device cuda --dtype bfloat16 --output $RUNS/phase0/reference-gpu
   $PY $S/gemma_soft_memory.py compare-vectors --reference $RUNS/phase0/reference-cpu --other $RUNS/phase0/reference-gpu/vectors.f32 --output $RUNS/phase0/compare-gpu-vs-cpu
   ```
   After step 6, the store's own rows: `compare-vectors --reference
   $RUNS/phase0/reference-cpu --store $MEMORILLA_ASSET_ROOT/vectors/embeddinggemma2-768`.
   Against Antfly (needs a running Antfly inference server with EmbeddingGemma
   2; only with the user's approval): `compare-vectors --reference
   $RUNS/phase0/reference-cpu --antfly-url http://HOST:PORT/ai/v1 --model
   <embedder name>`.
5. Run the two-GPU throughput probes in a new directory. The script makes
   the subset and its store, sweeps five recipes independently, samples all
   generation arms on training rows and exercises the real choice scorer.

   ```bash
   bash "$S/gemma_phase0_throughput.sh" "$P"
   cat "$P/projection.json"
   ```

   `choose-batch` picks the fastest successful probe after three warm-up
   steps with peak allocation at most 70 GiB and an integral accumulation
   count on eight GPUs. A CUDA out-of-memory error stops only that sweep.
   Any other failure or no compatible probe stops the script. It writes
   `batches.txt` in Stage 1, Stage 2, Stage 3, PV4, PMv2 order. Confirm
   memory and throughput on eight GPUs before scaling up. Keep trial
   outputs separate from full runs.

   `projection.json` includes initial and final validation. Stages 1 and 2
   have 9 and 8 passes respectively. Stage 3 has 21 passes over 48,002 rows.
   Each personalization run has six passes (PV4 1,755 rows and PMv2 2,059).
   Generation covers 318,152 rows, including five epochs on both sets of
   personalization validation runs and restatement after all three stages.
   These are linear scaling estimates. Allow extra time for loading, scoring,
   checkpoint I/O, replay pilots and export. Inspect `evaluation.unmeasured`
   and `precompute.run_on`.

6. Full precompute (all 41 splits, ~100 GB) on this 2-GPU VM, unless step 5's
   `precompute.hours_on_2_gpus` is above 12; then run the same command on the
   8-GPU node with `--nproc_per_node 8`. Then verify:
   ```
   torchrun --standalone --nproc_per_node 2 $S/gemma_soft_memory.py precompute --recipes all --require-full > $RUNS/phase0/precompute.log
   $PY $S/gemma_soft_memory.py verify-store --recipes all --require-full
   $PY $S/gemma_soft_memory.py compare-vectors --reference $RUNS/phase0/reference-cpu --store $MEMORILLA_ASSET_ROOT/vectors/embeddinggemma2-768 --output $RUNS/phase0/compare-store-vs-cpu
   ```
   Interrupted ranks resume from the unit markers by rerunning the same
   command. Rebuilding identical indices preserves split manifest digests.

### 7.10 Phases 1-3, evaluation and handoff (8-GPU node)

Transfer the finalized store and `$P/batches.txt` to the training node,
or mount the shared volume. Repeat the setup block in §7.9 and verify the
store on the training host. Resume a preempted training run with the same
command plus `--resume` if `resume.pt` exists. Otherwise use a fresh output
directory. Run each phase separately and inspect the validation reports
before proceeding. Never initialize Stage 1 from a probe.

```bash
read -r MB1 MB2 MB3 MBPV4 MBPMV2 < "$P/batches.txt"
T8="torchrun --standalone --nproc_per_node 8"
EV="$T8 $S/gemma_soft_eval.py generate"
SC="$PY $S/gemma_soft_eval.py score --scorer-device cuda"
# Phase 1: Stage 1 (15,468 steps), then restatement
$T8 $S/gemma_soft_memory.py train --recipe stage1 --reader-streams pooled --reader-dropout 0.1 --batch $MB1 --save-every 500 --output $RUNS/stage1
$EV --benchmarks enwiki --arms soft --candidate $RUNS/stage1 --output $RUNS/eval/stage1 && $SC --output $RUNS/eval/stage1
# Phase 2: Stage 2 with replay (12,063 steps), then restatement
$T8 $S/gemma_soft_memory.py train --recipe stage2-replay-pooled --init $RUNS/stage1 --batch $MB2 --save-every 500 --output $RUNS/stage2
$EV --benchmarks enwiki --arms soft --candidate $RUNS/stage2 --output $RUNS/eval/stage2 && $SC --output $RUNS/eval/stage2
# Phase 3: Stage 3 (5 epochs, 27,340 steps) and the personalization runs
$T8 $S/gemma_soft_memory.py train --recipe stage3 --init $RUNS/stage2 --batch $MB3 --save-every 500 --output $RUNS/stage3
$T8 $S/gemma_soft_memory.py train --recipe personalization-pv4 --init $RUNS/stage3/epoch-04 --batch $MBPV4 --output $RUNS/personalization-pv4
$T8 $S/gemma_soft_memory.py train --recipe personalization-pmv2 --init $RUNS/stage3/epoch-04 --batch $MBPMV2 --output $RUNS/personalization-pmv2
# epoch selection on the validation splits
for E in $RUNS/stage3/epoch-*; do
  $EV --require-full --split validation --benchmarks pv4,pmv2,factkg,triviaqa,narrativeqa --arms soft --candidate $E --output $RUNS/eval/validation/stage3/$(basename $E)
  $SC --output $RUNS/eval/validation/stage3/$(basename $E)
done
for K in pv4 pmv2; do for E in $RUNS/personalization-$K/epoch-*; do
  $EV --require-full --split validation --benchmarks $K --arms soft --candidate $E --output $RUNS/eval/validation/$K/$(basename $E)
  $SC --output $RUNS/eval/validation/$K/$(basename $E)
done; done
# Freeze the selection from validation before generating any final test rows
$PY $S/gemma_soft_eval.py select-epochs --require-full --run stage3=$RUNS/stage3 --run pv4=$RUNS/personalization-pv4 --run pmv2=$RUNS/personalization-pmv2 --validation-root $RUNS/eval/validation --output $RUNS/eval/selection.json
# test splits: three arms, FactKG noise, restatement of the Stage 3 reader
$EV --selection $RUNS/eval/selection.json --require-full --output $RUNS/eval/test
$EV --selection $RUNS/eval/selection.json --benchmarks factkg --arms soft-noise --output $RUNS/eval/test
$EV --selection $RUNS/eval/selection.json --benchmarks enwiki --arms soft --output $RUNS/eval/test
$SC --require-full --output $RUNS/eval/test --report-doc-tokens     # result.json / result.md + soundness verdict
# handoff for the Zig port
$PY $S/gemma_soft_eval.py export --stage3 $RUNS/stage3 --selection $RUNS/eval/selection.json --output $RUNS/handoff
```
Personalization uses a per-rank batch of 1 or 2 on eight GPUs for an
effective batch of 16. The maximum per-rank batch is 16 for Stages 1–2
and 8 for Stage 3.

#### Replay pilots before Stages 2 and 3

The loss averages over all labeled tokens in each optimizer step. A CPU audit
sampled 16,384 rows per setting from complete batches of the first epoch,
using seed 23 for the mixture and batch sampling. Longer EnWiki targets give
replay a large share of the labels.

| Recipe | Default rows | EnWiki label share | Trial rows | EnWiki label share |
|---|---:|---:|---:|---:|
| Stage 2 | 200,000 | 41.2% | 50,000 | 14.2% |
| Stage 3 | 35,000 | 61.0% | 5,000 | 18.9% |

These shares measure exposure. Compare quality on the same starting
checkpoint and step budget before choosing a cap for a full run.
A cap of zero retains EnWiki validation. Each history row records
`enwiki_examples`, `enwiki_answer_tokens` and `enwiki_token_share`.

```bash
replay_pilot() {
  local recipe=$1 init=$2 batch=$3 cap=$4
  local trial="$RUNS/pilots/$recipe-$cap"
  $T8 $S/gemma_soft_memory.py train --recipe "$recipe" --init "$init" --batch "$batch" \
    --enwiki-replay-rows "$cap" --max-steps 200 --warmup-ratio 0.1 \
    --skip-initial-eval --validation-slice 256 --output "$trial"
  $EV --split validation --benchmarks triviaqa,narrativeqa,factkg,enwiki --arms soft \
    --candidate "$trial" --limit 512 --eval-seed 23 --output "$trial/eval"
  $SC --output "$trial/eval"
}
# After Stage 1
for cap in 200000 50000; do replay_pilot stage2-replay-pooled "$RUNS/stage1" "$MB2" "$cap"; done
# After Stage 2
for cap in 35000 5000; do replay_pilot stage3 "$RUNS/stage2" "$MB3" "$cap"; done
```

Compare validation QA and EnWiki ROUGE-L in each trial's `eval/result.md`.
If a lower cap improves QA while preserving restatement, record that choice
and add `--enwiki-replay-rows CAP` to the corresponding full command. Start
from the previous full stage and recalculate the step budget for that cap.

### 7.11 What remains

- On the VM: steps 1-6 of section 7.9 and, with the user's approval, the
  Antfly embedder comparison on the GPU (the CPU comparison is done:
  section 7.5). On the 8-GPU node: section 7.10.
- The GPU (BF16) store is still to be checked against the SentencePiece
  reference (step 4) and, after the full precompute, `compare-vectors
  --store`.
- The live token-stream readers (`--reader-streams tokens|dual`, the earlier
  encoder-LoRA runs) still tokenize encoder input with `tokenizer.json`; they
  never read the store, and switching them would change their cached
  features, so they were left as they are.
- Not run here (GPU only): NCCL collectives, the CUDA dropout RNG, BF16
  numerics, batched generation speed and Qwen3-Embedding-4B choice scoring
  (tests use a deterministic fake embedder for it).
- The Zig port reads the handoff; its document width is 768 and its memory
  width 2560 (the Qwen `--soft-set` verifier assumes 2560-wide documents).
