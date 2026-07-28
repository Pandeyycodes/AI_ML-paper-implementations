# Self-RAG — Local Implementation with Ollama + FAISS

Implementation of the research paper **Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection** by Asai et al. (2023) · [arXiv:2310.11511](https://arxiv.org/abs/2310.11511) · ICLR 2024 (Oral, Top 1%)

---

## About the Paper

Standard RAG pipelines always retrieve — even when the question doesn't need it. And even when they do retrieve, there's no mechanism to check whether the retrieved passage is actually relevant, whether the generated answer is grounded in it, or whether the final response is useful at all. The model just generates and hopes for the best.

Self-RAG solves this by training an LM to reflect on its own generations using four special **reflection tokens** that are predicted inline during inference:

| Reflection Token | What it decides |
|---|---|
| `Retrieve` | Should we retrieve at all, or answer directly? |
| `ISREL` | Is the retrieved passage relevant to the question? |
| `ISSUP` | Is the generated answer supported by the passage? (`fully` / `partially` / `unsupported`) |
| `ISUSE` | How useful is the final answer overall? (score 1–5) |

These tokens make the model **controllable at inference time** — you can tune the balance between factuality and fluency based on your task. The paper showed that Self-RAG (7B and 13B) outperforms ChatGPT and retrieval-augmented Llama2-chat on open-domain QA, fact verification, and long-form generation tasks.

The key insight from the paper: *retrieval is not always helpful*. Indiscriminate retrieval can actually hurt performance on creative or conversational queries. Self-RAG only retrieves when it decides retrieval is needed — preserving the LLM's versatility for everything else.

---

## What I Built

I implemented the full Self-RAG inference algorithm from scratch using **Ollama** for local LLM inference and **FAISS** for vector search — no API keys, no cloud, no fine-tuning required.

The paper's original implementation trains a single LM to emit reflection tokens as part of its vocabulary using a trained critic model and GPT-4 generated supervision data. I replicated the same behaviour by **prompting llama3.2 as both the critic and the generator** — achieving the same reflection loop without any training overhead.

Everything runs locally on your machine.

---

## How It Works

```
User query
    │
    ▼
[Critic] decide_retrieval ──── no ──────────────────► generate_direct ──► Answer
    │ yes
    ▼
[Retriever] FAISS search with nomic-embed-text
    │ top-k docs
    ▼
[Critic] is_relevant ──── irrelevant ──► skip, try next doc
    │ relevant
    ▼
[Generator] generate_from_context
    │
    ▼
[Critic] is_sup ──── unsupported ──► revise_answer ──► re-check is_sup
    │ fully / partially
    ▼
[Critic] is_use (score 1–5)
    │
    ▼
Score = 0.3×relevance + 0.4×support + 0.3×utility
    │
    ├── score ≥ threshold ──────────────────────────► Final answer
    └── score too low ──► rewrite_question ──► loop back to retrieval
```

---

## Code Structure

The notebook `self_rag_local.ipynb` is organized into 4 classes that directly map to the paper's components:

**`Retriever`** — embeds all documents in `my_docs/` using `nomic-embed-text`, builds a FAISS `IndexFlatIP` with L2-normalized vectors, and does cosine similarity search at query time. The paper uses Contriever-MSMARCO; I used nomic-embed-text which runs fully offline via Ollama.

**`Critic`** — implements all four reflection tokens by prompting llama3.2 at temperature 0 (deterministic). Each method maps directly to a token from the paper:
- `decide_retrieval()` → `Retrieve` token
- `is_relevant()` → `ISREL` token  
- `is_sup()` → `ISSUP` token
- `is_use()` → `ISUSE` token

**`Generator`** — handles three generation paths: direct generation (no retrieval), grounded generation from a retrieved doc, and answer revision when `is_sup` comes back unsupported. Also handles question rewriting when the usefulness score is too low.

**`SelfRAG`** — ties everything together into the full inference loop from §4 of the paper. Iterates over retrieved docs, scores each candidate answer, and either accepts the best one or rewrites the question and tries again.

The scoring function I implemented:
```python
def _score(self, isrel, issup, isuse):
    rel = 1.0 if isrel == "relevant" else 0.0
    sup = {"fully": 1.0, "partially": 0.5}.get(issup, 0.0)
    use = (isuse - 1) / 4.0
    return 0.3*rel + 0.4*sup + 0.3*use
```

This weights groundedness (`ISSUP`) the most since factual accuracy is the primary goal of the system.

---

## Setup

Run once in your terminal:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
pip install ollama faiss-cpu numpy
```

Then put your `.txt` files in the `my_docs/` folder and run all cells in the notebook. The index builds automatically.

```
self_rag_project/
├── my_docs/
│   ├── your_document.txt
│   └── another_document.txt
└── self_rag_local.ipynb
```

---

## Usage

**Single query:**
```python
rag = SelfRAG(model="llama3.2", embed_model="nomic-embed-text")
rag.load_documents(DOCUMENTS)

result = rag.run("What causes climate change?")
print(result["answer"])
```

**Batch queries:**
```python
queries = [
    "How does DNA store genetic information?",
    "Write me a haiku about the ocean",   # skips retrieval — creative task
    "What is the best pasta recipe?",     # not in docs → no answer found
]
for q in queries:
    r = rag.run(q, verbose=False)
    print(r["answer"])
```

**Tunable parameters:**
```python
SelfRAG(
    top_k=3,           # how many docs to retrieve per query
    min_use_score=3,   # minimum is_use score to accept an answer (1–5)
    max_rewrites=2,    # how many times to rewrite the question before giving up
    max_revisions=1,   # how many times to revise an answer per doc
)
```

---

## Things to try

- Ask a creative question like "write me a poem" — watch `decide_retrieval → NO` and it skips retrieval entirely
- Ask something your docs don't cover — watch all docs get filtered as irrelevant and the system return "no answer found"
- Run with `verbose=True` to see every reflection token firing in real time

---

## Paper Reference

```bibtex
@inproceedings{asai2024selfrag,
  author    = {Asai, Akari and Wu, Zeqiu and Wang, Yizhong and Sil, Avirup and Hajishirzi, Hannaneh},
  title     = {Self-{RAG}: Learning to Retrieve, Generate, and Critique through Self-Reflection},
  booktitle = {The Twelfth International Conference on Learning Representations},
  year      = {2024},
  url       = {https://openreview.net/forum?id=hSyW5go0v8}
}
```
