# Sift

Production-grade hybrid RAG over "Attention Is All You Need". Dense and sparse retrieval fused with RRF, then reranked before generation.

Query → dense (NVIDIA `nemotron-3-embed-1b`, dim 2048) + lexical (BM25 / `pinecone-sparse-english-v0`) → reciprocal rank fusion → candidate set → reranker → top 4-6 → context builder → LLM.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add NVIDIA_API_KEY, PINECONE_API_KEY, PINECONE_INDEX_NAME
```

The Pinecone index must use `metric="dotproduct"` — hybrid search will not work with cosine or euclidean. See `storage/hybrid_store.ipynb`.

## Pipeline

| Stage | Where | What it does |
| --- | --- | --- |
| Ingestion | `injestion/data_processor.ipynb` | MinerU splits the PDF into `data/parsed/*.md` |
| Chunking | `injestion/chunking.py` | 1000/150 token windows over the parsed markdown |
| Dense embed | `embeddings/nvidia_embeddings.py`, `embeddings/dense_embed.py` | `nemotron-3-embed-1b`, dot product, dim 2048 |
| Sparse embed | `embeddings/sparse_embed.py` | `pinecone-sparse-english-v0` for the lexical arm |
| Index | `storage/hybrid_store.ipynb` | Upserts dense + `sparse_values` into namespace `hrbird` |
| Retrieve | `retriever/retriever.py` | `PineconeHybridSearchRetriever`, namespace `hrbird` |
| Rerank | `retriever/reranker.py` | NVIDIA hosted reranker, not yet wired into the pipeline |
| Generate | `chain/prompts.py`, `chain/rag_chain.py` | Prompting and generation, not yet built |

## Run

```bash
python main.py  # hybrid retrieval smoke test
```

Run from the repo root — imports are absolute from root (`from embeddings... import`, `from client... import`).

## Status

Hybrid retrieval and RRF fusion work. Reranking and generation are built but unwired, so there is no answer generation end-to-end yet.

## Visual (optional)

ColQwen2.5 image retrieval via ColPali. Requires `colpali-engine` plus the 8GB `vidore/colqwen2-v1.0` model. Skip for text-only use.

## Project notes
- 2026-12-10: clarified setup and usage notes
- 2026-12-10: clarified setup and usage notes
- 2026-12-10: clarified setup and usage notes
