# RAG for Better Learning

Ask questions about your course documents, or get a quiz or study summary from them, with page
citations. Search runs entirely on your computer (LangChain, FAISS, a cross-encoder). Answers
come from a GPT model if you set a key, or a local model through Ollama.

## Results

Measured on 540 pages of lecture slides (10 files) with hand-labelled questions. Settings were
chosen on 29 practice questions; the numbers below are from 56 other questions.

| Search setup | Right page first | Right page in top 4 | MRR | Median time |
|---|---|---|---|---|
| FAISS only | 54% | 79% | 0.63 | 11 ms |
| Keyword (BM25) | 36% | 54% | 0.44 | 2 ms |
| Hybrid | 57% | 75% | 0.64 | 13 ms |
| **Hybrid + reranker** | **61%** | **84%** | **0.70** | 496 ms |

**Refusing what the documents don't cover:** a threshold on the reranker score rejected 19 of 20
uncovered questions (95%) without calling the language model, while keeping 44 of 56 covered
ones (79%). Using embedding similarity instead rejected only 75%.

![retrieval](results/retrieval_modes.png)
![chunk size](results/chunk_size.png)
![refusal](results/refusal_gate.png)

### Read these with care
- The questions were drafted with an AI assistant from sampled slides, not collected from students.
- 56 questions is small: the 95% interval for "right page first" is about 48% to 75%.
- A hit means the labelled page, so a different slide with the same fact counts as a miss.
- The lecture slides are not included here. They belong to their authors.
- Answer quality from GPT or Ollama has **not** been measured yet.

## Run it
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```
For GPT, create a `.env` file:
```
OPENAI_API_KEY=your-key
OPENAI_MODEL=a-model-your-key-can-use
```
Without a key, install Ollama and run `ollama pull qwen2.5:3b`. Then put your PDFs in `docs` and:
```
.venv\Scripts\python ask.py docs
```
Commands: a plain question, `/quiz <topic>`, `/summary <topic>`.

**No key yet?** `.venv\Scripts\python ask.py docs --search` shows the matching pages without any language model.

Repeat the measurements on your own files with `python benchmark.py <folder> <questions.json>`.
The included questions only match the original slides.

## How it works
| Step | In plain words | File |
|---|---|---|
| Chunking | Pages are cut into 800-character pieces overlapping by 120 | `rag.py` |
| Embeddings + FAISS | Text becomes numbers; FAISS finds the nearest ones to the question | `rag.py` |
| BM25 | Keyword search, ignoring filler words | `rag.py` |
| Rank fusion | Ranking high in either list counts | `fuse` |
| Reranker | A second model reads question and piece together and re-sorts 20 candidates | `rag.py` |
| Refusal gate | A very low best score means "not found" before any model call | `agent.py` |
| Agent loop | The model checks the pieces; if they fall short it rewrites the search once | `agent.py` |
| Citation check | An answer citing nothing, or a source that doesn't exist, is replaced by "not found" | `agent.py` |

## Design decisions
- **A reranker on top of hybrid search.** It raised MRR from 0.63 to 0.70 and made search much slower; half a second is fine for studying.
- **Refuse before calling the model.** A low reranker score ends the run, so uncovered questions cost nothing.
- **800-character chunks.** 800 and 1200 tied best on practice questions; 400 was worse.
- **Known gaps.** About 1 in 6 questions has no right page in the top 4, and the gate wrongly refuses about 1 in 5 covered questions.
