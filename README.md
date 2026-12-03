@"
# Local Document RAG Pipeline (ChromaDB + Gemini)

A Retrieval-Augmented Generation (RAG) system that ingests local documents, splits them into overlapping chunks, stores vector embeddings in **ChromaDB**, and answers questions grounded strictly in retrieved context.

## How It Works
1. **Ingestion (`ingest.py`)**: Reads `.pdf`, `.md`, and `.txt` files from `./data`, splits them using `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=100`), generates embeddings locally via `all-MiniLM-L6-v2`, and saves them to a persistent ChromaDB collection.
2. **Retrieval & Generation (`query.py`)**: Embeds the user's question, fetches the top-$k$ matching chunks using cosine similarity, and injects them into the LLM prompt with strict grounding instructions.

## Setup & Usage
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key"

# 1. Chunk, embed, and store documents
python ingest.py

# 2. Run retrieval verification and With-RAG vs. Without-RAG comparison
python query.py