# Agentic Hybrid RAG for Technical Docs and Financial Filings

A retrieval-augmented generation (RAG) system for technical papers and financial filings.

Planned pieces:

- **Hybrid retrieval**: dense vector search (FAISS + fastembed) + BM25 (rank_bm25)
- **Cross-encoder reranking**: Jina AI Rerank API
- **Query routing**: local index vs. web search
- **Strict citation grounding**: answers cite the exact source and page

**Status**: in progress. Ingestion is working; retrieval, reranking, routing, the API, and evaluation come in later steps.

## Repository layout

```
.
├── data/            # source documents (PDF + Markdown) and chunks.json
├── eval/            # evaluation scripts and results (later)
├── src/
│   └── ingest.py    # parse documents and build token-bounded chunks
├── tests/           # pytest tests (later)
├── .env.example     # names of the environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then paste your API keys into .env
```

Tested with Python 3.9 on macOS (Intel). `faiss-cpu` is pinned to `1.9.0.post1`, the newest version with a wheel for that platform.

## Environment variables

| Name | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | LLM calls (Google AI Studio free tier) |
| `JINA_API_KEY` | Reranker calls (Jina AI free tier, 10M tokens) |
| `GROQ_API_KEY` | Optional alternative LLM provider (Groq) |
| `GROQ_MODEL` | Groq model id (default `openai/gpt-oss-120b`) |
| `GEMINI_MODEL` | Gemini model id (default `gemini-3-flash-preview`) |
| `JINA_RERANK_MODEL` | Jina reranker model id (default `jina-reranker-v3.5`) |

`.env` is ignored by git. Never commit real keys.

## Ingest

```bash
python src/ingest.py
```

What it does:

- Reads PDFs page by page with `pypdf`; reads Markdown files as a single page.
- Splits each document into **500-token windows with a 50-token overlap**. A token is a word or a punctuation mark.
- Chunks can cross page boundaries. The reported `page` is the page where the chunk starts.
- Writes `data/chunks.json`: a list of `{"chunk_id", "source", "page", "text"}`.

Options: `--data-dir data --output data/chunks.json --chunk-size 500 --overlap 50`.

## Corpus (`data/`)

22 documents, about 1,500 chunks at ~496 tokens per chunk:

- **12 technical PDFs from arXiv**: RAG (2005.11401), DPR (2004.04906), ColBERTv2 (2112.01488), HyDE (2212.10496), Self-RAG (2310.11511), CRAG (2401.15884), Lost in the Middle (2307.03172), HNSW (1603.09320), RAGAS (2309.15217), ReAct (2210.03629), RAG survey (2312.10997), BERT (1810.04805).
- **10 financial filings from SEC EDGAR**, converted from HTML to Markdown: Apple 10-K; 10-Qs for Apple, Microsoft, NVIDIA, JPMorgan, Walmart, Amazon; 8-K earnings releases for Microsoft, JPMorgan, Amazon.

SEC filings are public records. arXiv papers keep their own licenses.
