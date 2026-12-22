# Training Gemmarilla on eight H100s

We rented eight H100s, gave Gemma a fact-checking test, and got “False” 497 times in 512 tries.

We checked the prompts, the scoring code and the balance of true and false claims in the training set. Everything looked fine. Then we printed the labels in the order the GPUs saw them. Of the first 3,194 claims, **one was true**.

How did a database team end up counting true and false claims? When you put a document into [Antfly](https://antfly.io/), you can have the database split it into passages and run an embedding model on each one. That gives you a vector, a list of numbers, for each passage. Once the search index is ready, you’ve already paid for that inference.

We wanted to know what else those vectors could do. Could Gemma answer a question directly from them, without fetching the text?

Stanford’s [Memorilla](https://memory.stanford.edu/) showed how to do it with Qwen. We wanted to see how much of that ability would survive with smaller vectors and a much smaller memory reader. We called our version **Gemmarilla**.

Once the embeddings were ready, the main training and evaluation runs took **12 hours and 25 minutes on eight H100s**, about **$456** in GPU time. Across eight benchmarks, Gemmarilla averaged **47.76** to Memorilla’s **49.68**, with about a tenth as many trainable parameters per reader.

![Gemmarilla scored 1.68 points above Stanford’s Memorilla on PersonalizationV4 and below it on the other seven tasks. The largest gap was 5.67 points on FactKG.](gemmarilla-benchmarks.svg)

## What can you tell Gemma in 16 tokens?

Suppose you’ve saved a year of meeting notes and you ask, “Which city hosted the annual research retreat?”

A common way to answer that question is retrieval-augmented generation, or RAG. Our version embeds the question, finds the five passages whose vectors are most similar, and puts their text into Gemma’s prompt.

Gemmarilla starts with the same vectors. A small neural network called a *reader* uses the question to decide what to pull from every passage in the collection. It gets two passes over the vectors. Its entire output fits into 16 positions in Gemma’s prompt.

![EmbeddingGemma 2 encodes each passage once and each question at request time. RAG-5 fetches up to five passages as text. Gemmarilla reads all the vectors and sends 16 memory tokens to Gemma 4. Both paths include the original question.](gemmarilla-rag-flow.svg)

How do you put a vector into a text prompt? We borrowed a trick from Gemma’s image support. Our [training code](../zig/pkg/inference/scripts/memorilla/gemma_soft_memory.py) puts 16 image placeholders in the prompt. After Gemma looks up the token embeddings, we replace those 16 rows with the reader’s output. There’s no image involved and no 16-word summary you can print. Gemma still gets the question in plain text.

Ask about the budget meeting instead, and the reader produces 16 new memory tokens from the same stored vectors. The prompt stays short, but the reader’s work grows with the collection. We tested collections like one user’s history or one story. Scanning a million of our vectors per question would mean reading about 1.54 GB at half precision.

<details>
<summary>Inside the reader, from 768 numbers per passage to 16 memory tokens</summary>

The reader starts each request with the same 16 learned vectors. We call them slots. First the slots attend to the question vector. Then two cross-attention blocks update the slots using the same matrix of passage vectors. Each block has its own weights.

![The 16 slots attend first to the question and then twice to the passage vectors. The reader projects each slot from 768 to 2,560 dimensions and replaces 16 placeholder embeddings in the Gemma 4 prompt.](gemmarilla-reader.svg)

In the equations, `LN` is layer normalization and `FFN` is a feed-forward network. The three inputs to attention are queries, keys and values, in that order. The query in each passage lookup is a slot that already carries information about the question.

Gemma 4 also looks up a small embedding for each token at each layer. We use the padding ID (`0`) for those lookups at the 16 memory positions, so the image placeholder IDs don’t leak into the decoder.

</details>

## Getting the data onto the cluster

It took a few days to get eight H100s together on Lambda Cloud. For data preparation we only needed two. We ran [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) over the questions and passages in [Memorilla-Data](https://huggingface.co/datasets/memorilla/Memorilla-Data), starting with English Wikipedia. After 2 hours and 50 minutes, we had 65.3 million vectors across 41 dataset splits, about 100 GB. We saved them on a shared Lambda filesystem and mounted it on the training machine.

We could reuse the vectors throughout training because we kept the encoder, EmbeddingGemma 2, frozen. We also froze the decoder, Gemma 4 E4B IT, which writes the answer. Only the reader between them learned anything.

| Component | Gemmarilla | Stanford Memorilla |
| --- | ---: | ---: |
| Encoder | EmbeddingGemma 2 | Qwen3-Embedding-4B |
| Numbers stored per passage | 768 | 2,560 |
| Trainable parameters per reader | 18.5 million | 194.1 million |
| Memory tokens per question | 16 | 16 |
| Numbers per memory token | 2,560 | 4,096 |
| Decoder | Gemma 4 E4B IT | Qwen3-8B |

Several matrices in the reader grow with the square of the passage vector’s width. That’s how a little over a threefold reduction in width gets us roughly a tenfold reduction in reader size. Each Gemmarilla reader takes 74 MB in 32-bit floats. You still need both base models. [Google counts E4B](https://gemma.ai/models/gemma-4/model-card/) as 4.5 billion effective parameters, or 8 billion including its embedding tables.

## What the eight GPUs did

**First we asked Gemma to reconstruct Wikipedia passages.** We started with a randomly initialized reader and nearly two million training examples. Each GPU took 16 examples at a time. Even with Gemma’s weights frozen, we had to work backward through Gemma’s predictions to calculate how to change the reader. We combined the gradients across all eight GPUs and updated the reader once per 128 examples.

**Then we taught the reader to answer questions and summarize.** We mixed ten datasets, including SQuAD, DROP and CNN/DailyMail, with 200,000 Wikipedia examples. We kept bringing back those passages so the reader would keep practicing reconstruction.

**Finally we trained on the eight benchmark tasks.** We made five passes over their training splits, adding 35,000 Wikipedia examples each time. We also trained separate readers for two personalization tasks, where the model has to infer someone’s preferences from their conversation history.

One surprise was how much Wikipedia we were still training on. In the five-pass run, it accounted for about **10% of examples and 62% of the tokens we scored**. We averaged the training loss over tokens. Reconstructing a paragraph gave the reader hundreds of chances to be wrong. Answering “True” gave it very few.

### How we shuffled a balanced dataset and got almost all false claims

Our fact-checking pilot used FactKG, a dataset of claims to check against supplied facts. To keep disk reads local, our sampler shuffled groups of rows in the Parquet files, then shuffled the rows inside each group.

The first group it picked contained **7,819 false claims and five true ones**. In 200 training steps we never got to the second FactKG group. We’d shuffled twice and still barely shown the reader a true claim.

We reran the pilot, shuffling all the FactKG row IDs together. We left every other task and every Wikipedia example in the same position.

| Same 200-step pilot | Shuffled within groups | Shuffled across FactKG |
| --- | ---: | ---: |
| True claims among the first 3,194 | 1 | 1,579 |
| Balanced accuracy on 512 validation questions | 52.29% | 61.10% |

Balanced accuracy gives true and false claims equal weight. Next time, we’ll count the labels the sampler hands to the GPUs in the first few minutes of training.

### The GPU bill

We paid $36.72 an hour for all eight H100s. A third of our GPU budget went to the five passes over the benchmark tasks, including two failed launches.

![The main run cost an estimated $456.08 over 12 hours and 25 minutes. Benchmark training took 33% of the budget, Wikipedia reconstruction 26%, question answering and summarization 20%, evaluation 12% and personalization 9%.](gemmarilla-gpu-cost.svg)

<details>
<summary>View the time and cost figures as a table</summary>

| Work | Wall time | Estimated cost |
| --- | ---: | ---: |
| Wikipedia reconstruction | 3h 13m | $117.87 |
| Mixed question answering and summarization | 2h 32m | $92.95 |
| Five passes over the benchmark tasks, including two failed launches | 4h 08m | $151.93 |
| Two personalization runs | 1h 06m | $40.65 |
| Checkpoint selection and final evaluation | 1h 26m | $52.68 |
| **Total** | **12h 25m** | **$456.08** |

</details>

Both failed launches ran out of GPU memory just after validation. Releasing cached allocations after validation and changing the allocator settings let us keep the batch size.

The pilot comparisons added about $18 to the bill. **The $456 estimate covers the main run only.** It excludes those pilots, the two-GPU embedding run, other diagnostics, setup, idle time and storage.

## How close did we get to Memorilla?

We picked checkpoints using validation scores where available and locked in our choices before running the tests. Four tasks used the final general reader, TriviaQA and NarrativeQA used an earlier checkpoint, and each personalization task got its own reader.

We ran Gemma three ways on the same questions. It got the question alone, the question with five retrieved passages, or the question with 16 memory tokens. The last column comes from [Table 11 of the Memorilla paper](https://arxiv.org/html/2610.21375v3#A5.T11). We didn’t rerun Stanford’s Qwen benchmarks.

| Benchmark | Metric | Gemma alone | Gemma RAG-5 | Gemmarilla | Memorilla · Qwen3-8B |
| --- | --- | ---: | ---: | ---: | ---: |
| PersonalizationV4 | Accuracy | 58.11 | 63.87 | **68.33** | 66.65 |
| PersonaMem-v2 | Accuracy | 26.34 | 28.34 | **40.70** | 44.60 |
| FactKG | Accuracy | 58.36 | 70.48 | **78.66** | 84.33 |
| TriviaQA | Exact match | 39.80 | 50.80 | **54.20** | 57.00 |
| NarrativeQA | ROUGE-L | 8.62 | 9.01 | **18.43** | 19.31 |
| PubMedQA | Accuracy | 17.00 | 59.00 | **58.00** | 59.00 |
| LaMP-4 | ROUGE-L | 5.72 | 6.07 | **16.69** | 18.15 |
| LaMP-7 | ROUGE-L | 35.94 | 39.90 | **47.07** | 48.37 |
| **Mean** | Equal weight per task | 31.24 | 40.93 | **47.76** | 49.68 |

Scores run from 0 to 100. Exact match checks whether the answer matches a reference after normalization. ROUGE-L measures how much of the reference wording appears in the right order.

The **1.92-point gap** between Gemmarilla and Memorilla is a rough comparison across different metrics, model pairs and training recipes. Using one shared reader for all six general tasks and keeping the two personalization specialists, closer to Stanford’s setup, gave us **47.66**.

Gemmarilla came out ahead of Memorilla on PersonalizationV4 and trailed most on FactKG. FactKG also gave us a useful sanity check. When we replaced the document vectors with random noise, accuracy fell from **78.66% to 57.96%**, almost exactly where Gemma landed without documents.

Our largest gain over RAG came on PersonaMem-v2, where accuracy went from 28.34% to 40.70%. If someone’s preferences emerge over months of conversations, which five passages would you pick?

Across six of the eight tasks, the 95% confidence interval for the gain over RAG stayed above zero. TriviaQA and PubMedQA were inconclusive. We resampled the same questions in pairs 10,000 times for one training run. Those intervals apply only to the Gemma comparisons. Our baselines also often hit the answer length limit on the two personalization tasks and LaMP-4.

We uploaded the four readers and [evaluation results to Hugging Face](https://huggingface.co/antflydb/Gemmarilla-E4B) and backed up the training data, vectors, checkpoints and reports to S3-compatible storage.

## What the reader forgot

We made up a town and gave both models the same two sentences.

> The 2010 census recorded 1,765 residents in Alder Bay. The town had 668 households.

How many residents lived in Alder Bay in 2010? Gemmarilla said **1,286**. Memorilla said **1,123**. There was only one passage, so neither model could have retrieved the wrong one.

We saw the same problem in the Wikipedia reconstructions. Gemma remembered Yale, the 1951 football season and the Yale Bowl. It turned a 2–5–2 record into 5–3–1. Across 512 passages, only 21% of the distinct numbers in the originals reappeared in the corresponding reconstructions.

### Testing a span head on a DGX Spark

We tried letting Gemma look at the text when an exact answer might matter. We trained a separate network called a *span head* to read the two passages most similar to the question and mark where a likely answer starts and ends. If the score clears a threshold, Gemma gets up to 32 original tokens around that answer alongside its 16 memory tokens.

In the Alder Bay example, the span head picked out “1,765” and the entire two-sentence passage fit in 28 tokens. Gemma now answered **1,765**. We changed the population to 2,043 and the answer changed to 2,043.

![The span head re-encodes the passage with the question. Its score clears the threshold, so Gemma 4 gets the original 28 tokens alongside the 16 memory tokens. The answer changes from 1,286 to 1,765.](gemmarilla-span-head.svg)

The margin in the diagram is the score for the best span minus the score for picking no span. If it falls below the threshold, Gemma still answers from memory alone. We tested that decision on [all eight benchmarks](../zig/pkg/inference/scripts/memorilla/GEMMARILLA.md#optional-exact-token-memory).

For this separate experiment we recomputed the embeddings for four test sets on the Spark and reused the H100 embeddings for the other four. That’s one reason the starting scores differ slightly from the H100 run. We used identical vectors for both versions on the Spark. The head supplied an excerpt on 18,871 of 32,860 questions.

| Selected results on the Spark | Reader alone | With span head |
| --- | ---: | ---: |
| TriviaQA exact match | 54.00 | 63.20 |
| NarrativeQA ROUGE-L | 18.45 | 20.12 |
| PersonaMem-v2 accuracy | 40.92 | 38.24 |
| LaMP-7 ROUGE-L | 46.90 | 43.65 |
| **Mean across all eight tasks** | **47.89** | **48.01** |

On the 500 TriviaQA questions, the excerpt rescued 71 wrong answers and spoiled 25 correct ones. That put us above Stanford’s published 57.00, with a larger prompt and access to the source text. The reader alone did better on five tasks, including both personalization benchmarks. PubMedQA was inconclusive.

We kept the 16-token reader as the default. But would we throw away the text after indexing it? No. Gemmarilla could pick up preferences scattered across months of conversations and still get the population of a town wrong with just two sentences to work from. For a census figure, we want to be able to point to the sentence it came from.

## Try it yourself

The [comparison playground](../zig/pkg/inference/web/memory/README.md) has six recorded examples. You can explore them without a GPU or model weights. From the Antfly repository root, run this with Node.js 22 or later.

```sh
HOST=127.0.0.1 PORT=8794 node zig/pkg/inference/web/dev-server.mjs
```

Open [the playground](http://127.0.0.1:8794/memory/) and choose **A distraction**. The budget meeting is in Rome and the research retreat is in Berlin. Swap Berlin for Lisbon. Both times, the search embeddings rank the retreat first. Both times, Gemmarilla answers Rome. Select **Dual-layer head** to see the excerpt that changes its mind.

For your own questions, the [Gemmarilla model card](https://huggingface.co/antflydb/Gemmarilla-E4B) includes a Python example. You’ll need access to the reader and both Google models. The experimental span head is separate from the download.
