# Teaching Gemma to read document vectors in 16 memory tokens

In our first fact-checking pilot, Gemma answered “False” 497 times in 512 tries. We checked the prompts, the scorer and the class balance. The training set was almost perfectly balanced. Then we printed the labels in the order the model saw them. Of the first 3,194 claims, exactly **one** was true.

We got here by asking a database question. At Antfly we already store embeddings for search. Could a language model answer a question directly from those vectors, without fetching the text?

We adapted Stanford’s [Memorilla](https://memory.stanford.edu/) to Gemma 4 E4B. We call the result **Gemmarilla**. Training the reader and running the final evaluation cost about **$456** on eight H100s. It beat our top-five retrieval baseline on six of eight benchmarks with 95% confidence intervals above zero. It also confidently invented a census.

## Try changing one fact

[Run the comparison playground locally](../zig/pkg/inference/web/memory/README.md) and swap Tokyo for Paris. We asked both models the same question in six short experiments. Here are four of them.

> Which city hosted the annual research retreat?

| Source facts | Gemmarilla · Gemma | Memorilla · Qwen |
| --- | --- | --- |
| Retreat in Tokyo | Tokyo | Tokyo |
| Retreat in Paris | Paris | Paris |
| Budget meeting in Rome, retreat in Berlin | Rome | Berlin |
| Budget meeting in Rome, retreat in Lisbon | Rome | Lisbon |

Both models followed the swap in the first pair. In the second pair, Gemma latched onto the wrong event. The browser computes the cosine similarity of each passage to the question. EmbeddingGemma ranked the Berlin retreat (0.866) ahead of the Rome meeting (0.722), yet the answer was Rome. Both passages reached the reader.

Try the census pair, too. When we gave the town 1,765 residents, Gemma answered 1,286 and Qwen answered 1,123.

We recorded the text answers on a DGX Spark using the general readers and invented passages. With local weights you can also run both readers in WebAssembly on the saved inputs. Gemmarilla weights are currently private. You can explore the answers and compute similarity scores without them.

For fresh questions we built a [native Zig runner](../zig/pkg/inference/scripts/memorilla/GEMMARILLA.md) in Antfly. It runs the encoder, reader and decoder on CPU. We checked the reader against 320 examples saved during the H100 evaluation. The lowest cosine similarity between the two implementations’ memory outputs was 0.9999968. That tells us the port preserved the calculation. The Rome example shows why we also check what the model says.

## What fits in 16 tokens?

![The same question and document vectors feed two paths. RAG sends five retrieved passages to Gemma as text. Gemmarilla sends 16 learned vectors.](gemmarilla.svg)

Our RAG baseline ranks chunks by cosine similarity to the question and puts the five best passages in the prompt. Gemmarilla gets the vector for every chunk in the question’s collection. EmbeddingGemma 2 represents each chunk as 768 numbers. The reader starts with 16 learned vectors, conditions them on the question, then uses two rounds of cross-attention to read the chunks. It projects the result into 16 rows of 2,560 numbers each, the width Gemma expects for a token embedding.

The decoder still gets the question as text. The 16 rows are its entire view of the documents. They bypass the tokenizer. You can reuse document vectors for another question, but you have to run the reader again.

This moves work around. The decoder’s document context stays fixed while the reader’s work grows with the number of chunks. At FP16, a million 768-dimensional vectors occupy about 1.54 GB before indexing. Scanning those for every request would be expensive. We evaluated bounded collections and haven't measured an end-to-end latency advantage over retrieval.

## What we trained

We froze both Google models. Our reader has 18.5 million parameters and takes 74 MB in FP32. Stanford’s Qwen3-8B reader has 194.1 million parameters. Much of the difference comes from the encoder width. Qwen3-Embedding-4B emits 2,560 numbers per chunk, and several reader matrices grow with the square of that width.

We precomputed 65.3 million vectors across 41 splits of [Memorilla-Data](https://huggingface.co/datasets/memorilla/Memorilla-Data). Then we trained the reader to reconstruct Wikipedia passages, mixed in QA and summarization, and finally trained on eight downstream tasks. We kept replaying Wikipedia passages to limit forgetting. In the last stage, those passages made up only 10% of examples but **62% of supervised tokens**. A paragraph contributes a lot more to a token-averaged loss than “True” does.

That last stage is where the fact-checking pilot went wrong. Our sampler shuffled Parquet row groups and shuffled within each group to keep reads local. The first FactKG group it visited had 7,819 false claims and five true ones. The entire 200-step pilot stayed inside that group.

We repeated the pilot after globally shuffling just the FactKG row IDs. We kept the positions of the other tasks and the Wikipedia replay examples fixed. Now the first 3,194 claims contained 1,579 true examples. Balanced accuracy on the same 512 validation questions rose from **52.29% to 61.10%**. The most useful debugging tool was a count of labels by training step.

## Did Gemma actually use the memory?

On the full FactKG test, Gemmarilla scored **78.66%**. When we replaced each document vector with Gaussian noise of the same length, accuracy fell to **57.96%**, close to Gemma’s **58.36%** without documents.

We selected checkpoints on validation data and froze the mapping before testing. Two personalization tasks used separate fine-tunes. TriviaQA and NarrativeQA used an earlier checkpoint than the other four general tasks.

| Benchmark | Metric | Gemma alone | Gemma RAG-5 | Gemmarilla | Published Memorilla |
| --- | --- | ---: | ---: | ---: | ---: |
| PersonalizationV4 | Accuracy | 58.11 | 63.87 | 68.33 | 66.65 |
| PersonaMem-v2 | Accuracy | 26.34 | 28.34 | 40.70 | 44.60 |
| FactKG | Accuracy | 58.36 | 70.48 | 78.66 | 84.33 |
| TriviaQA | Exact match | 39.80 | 50.80 | 54.20 | 57.00 |
| NarrativeQA | ROUGE-L | 8.62 | 9.01 | 18.43 | 19.31 |
| PubMedQA | Accuracy | 17.00 | 59.00 | 58.00 | 59.00 |
| LaMP-4 | ROUGE-L | 5.72 | 6.07 | 16.69 | 18.15 |
| LaMP-7 | ROUGE-L | 35.94 | 39.90 | 47.07 | 48.37 |

Scores run from 0 to 100. The equal-weight mean was **47.76**, 1.92 points behind [Stanford’s published 49.68](https://arxiv.org/html/2610.21375v3). That average mixes metrics and compares different model pairs across studies. Using one shared reader for all six general tasks and keeping the two specialists gave us 47.66.

For our three Gemma runs we compared the same test questions using 10,000 paired bootstrap samples. TriviaQA and PubMedQA were inconclusive against RAG-5. The intervals cover variation across questions for one training seed. Baseline answers often hit the generation limit on the personalization tasks and LaMP-4. A reranker, more passages or different output budgets could change the comparison.

## What the GPU bill covers

| Work on eight H100s at $36.72 per hour | Elapsed time | Estimated cost |
| --- | ---: | ---: |
| Wikipedia reconstruction | 3h 13m | $117.87 |
| Mixed QA and summarization | 2h 32m | $92.95 |
| Five downstream epochs, including two failed launches | 4h 08m | $151.93 |
| Two personalization runs | 1h 06m | $40.65 |
| Validation selection and final evaluation | 1h 26m | $52.68 |
| **Total** | **12h 25m** | **$456.08** |

The two failed launches ran out of GPU memory just after validation. Releasing cached allocations after validation and changing the allocator settings let us keep the batch size. Replay pilots and their comparison runs added about $18. Precomputing the 100 GB of vectors took another 2h 50m on two H100s. The table excludes that rental, other diagnostics, setup, idle time and storage.

## When we still want the text

On 512 Wikipedia reconstructions, the final reader scored 19.22 ROUGE-L. In 62% of outputs, a six-word sequence appeared at least three times. Only 21% of the distinct numbers in the references reappeared in the corresponding outputs.

One example sticks with us. Gemma remembered Yale, the 1951 football season and the Yale Bowl. It turned a 2–5–2 record into 5–3–1. For Antfly, the next experiment is to let memory guide a lookup and use the original passage to verify the answer. Sometimes you need the box score.
