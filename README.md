# Information Retrieval Engines: Lexical (BM25 / TF-IDF) & Dense Semantic Search

Two complementary Information Retrieval (IR) systems built during the MSc Computing (Artificial Intelligence) programme at **Dublin City University**, covering both **classical lexical inverted-index search at scale** and **neural dense vector retrieval**:

1. **[`1-gutenberg-search-engine/`](1-gutenberg-search-engine/)** — Pure-Python full-text search engine built **from scratch** (zero external search libraries) to index and rank ~70,000 Project Gutenberg eBooks (~10 GB plain text) across three retrieval models: **Structured Metadata Search**, **TF-IDF Vector Space Model (VSM)**, and **Okapi BM25**.
2. **[`2-semantic-transcript-search/`](2-semantic-transcript-search/)** — Zero-disk, in-memory **dense semantic search engine** over **CASTLE 2024** egocentric video transcripts using **Sentence-BERT (`all-MiniLM-L6-v2`)** embeddings and PyTorch cosine similarity, alongside a comparative architectural report evaluating **OpenAI CLIP + FAISS** multimodal video retrieval.

---

## Repository Layout

```text
├── 1-gutenberg-search-engine/
│   ├── search_engine.py              # Pure-Python inverted index + Structured, TF-IDF VSM & BM25 CLI
│   └── sample_outputs/               # Top-100 ranked TSV outputs across 6 benchmark queries x 3 models
├── 2-semantic-transcript-search/
│   ├── semantic_search.py            # CLI dense retrieval script over .tar.gz transcript archives
│   ├── semantic_search_colab.ipynb   # Original Colab execution notebook
│   └── sample_outputs/               # Top-10 ranked video segments across 10 semantic queries
├── reports/
│   ├── gutenberg_search_engine_report.pdf
│   └── multimodal_retrieval_castle2024_report.pdf
└── requirements.txt
```

---

## Part 1: Project Gutenberg Full-Text Search Engine (`1-gutenberg-search-engine`)

### Architecture & Design
- **Custom Tokeniser & Ingestion:** Streams `<gutenberg_id>.txt` files and `metadata.csv`, normalising archaic punctuation via regex tokenisation (`\b\w+\b`) without external NLP frameworks.
- **In-Memory Inverted Index:** Nested `defaultdict` mapping `term -> {doc_id: term_frequency}` with $O(1)$ average lookup time, tracking corpus size $N$, per-book lengths $dl$, and average document length $\text{avgdl}$.
- **Three Ranking Paradigms Compared:**
  1. **Structured Metadata Overlap:** Normalised query-token overlap across `title`, `author`, and `gutenberg_bookshelf`.
  2. **Vector Space Model (TF-IDF):** Sublinear log-TF weighting $(1 + \ln \text{tf}) \cdot \ln(N / \text{df})$.
  3. **Okapi BM25 ($k_1 = 1.5, b = 0.75$):** Saturating term frequency and document-length normalisation to prevent book-length bias and stop-word domination (e.g. `"to be, or not to be"`).
- **Contextual Snippet Generator & Interactive CLI:** Returns exact matching line previews and line numbers in sub-second query latency once indexed.

### Run Locally

```bash
# Index a corpus folder and launch the interactive BM25 query shell
python 1-gutenberg-search-engine/search_engine.py \
    --books-dir path/to/books \
    --metadata path/to/metadata.csv

# Optional: index a 5,000-book subset on low-RAM machines and export TSV benchmarks only
python 1-gutenberg-search-engine/search_engine.py \
    --books-dir path/to/books \
    --metadata path/to/metadata.csv \
    --max-books 5000 \
    --no-interactive
```

---

## Part 2: Dense Semantic Video Transcript Search (`2-semantic-transcript-search`)

### Architecture & Design
- **Zero-Disk Archive Streaming:** Streams compressed `.tar.gz` participant transcript archives directly in memory (`tarfile.open(..., "r:gz")`), filtering macOS resource forks (`._*`) and extracting segment timestamps without exhausting local or cloud disk quotas.
- **Dense Vector Retrieval:** Encodes transcript segments and natural-language queries into 384-dimensional embeddings via `sentence-transformers/all-MiniLM-L6-v2` and ranks segments using cosine similarity (`torch.topk`).
- **Multimodal Trade-Off Analysis:** Accompanying technical report ([`reports/multimodal_retrieval_castle2024_report.pdf`](reports/multimodal_retrieval_castle2024_report.pdf)) contrasts **CLIP + FAISS** visual keyframe search against **Sentence-BERT** transcript search across visual object queries (e.g. *"small yellow octopus toy"*) vs. conversational/action queries (e.g. *"somebody complimenting the food"*).

### Run Locally

```bash
pip install -r requirements.txt

# Run a custom semantic query against CASTLE .tar.gz transcript archives
python 2-semantic-transcript-search/semantic_search.py \
    --transcripts-dir path/to/transcripts \
    --query "somebody operating the coffee machine" \
    --top-k 10

# Or generate all 10 benchmark TSV files
python 2-semantic-transcript-search/semantic_search.py \
    --transcripts-dir path/to/transcripts \
    --outputs-dir outputs
```
