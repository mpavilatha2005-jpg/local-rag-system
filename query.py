import os
import chromadb
from google import genai
from google.genai import types

DB_DIR = "./chroma_db"
COLLECTION_NAME = "knowledge_base"
MODEL_ID = "gemini-3.5-flash-lite"


def retrieve_chunks(question: str, top_k: int = 8) -> list[dict]:
    """Step 4: Embed the question and fetch the top-k closest chunks from ChromaDB."""
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    results = collection.query(
        query_texts=[question],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved.append(
            {
                "source": meta["source"],
                "chunk_index": meta["chunk_index"],
                "similarity": round(1 - dist, 4),
                "text": doc,
            }
        )
    return retrieved


def ask_without_rag(client: genai.Client, question: str) -> str:
    """Baseline: Plain LLM call with NO retrieved documents."""
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=question,
    )
    return response.text


def ask_with_rag(client: genai.Client, question: str, chunks: list[dict]) -> str:
    """Step 5: Inject retrieved chunks into the prompt and ground the LLM response."""
    context_text = "\n\n---\n\n".join(
        f"Source: {c['source']} (Chunk {c['chunk_index']})\n{c['text']}"
        for c in chunks
    )

    system_instruction = (
        "You are a precise technical assistant. Answer the user's question ONLY using "
        "the provided context excerpts. Cite the source filename. "
        "If the answer is not in the context, say: 'I cannot answer this based on the provided documents.'"
    )

    prompt = f"""CONTEXT EXCERPTS:
{context_text}

QUESTION:
{question}
"""

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
        ),
    )
    return response.text


def main():
    if not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("Missing GEMINI_API_KEY! Run: $env:GEMINI_API_KEY='your-key'")

    ai_client = genai.Client()

    # Question ONLY answerable from your ingested documents
    question = (
        "What protocol and UDP port does Project Zephyr use, what is its max datagram size, "
        "and what CLI command must engineers run instead of `kubectl delete pod` during a Sev-1?"
    )

    print("=" * 70)
    print(f"TEST QUESTION:\n{question}")
    print("=" * 70)

    # 1. Show Retrieved Chunks
    chunks = retrieve_chunks(question, top_k=14)
    print("\n[1] RETRIEVED CHUNKS FROM CHROMADB:")
    for i, c in enumerate(chunks, 1):
        print(f"  {i}. {c['source']} (Chunk {c['chunk_index']}) | Similarity: {c['similarity']}")

    # 2. Run Without RAG
    print("\n" + "=" * 70)
    print("[2] WITHOUT RAG (Plain LLM — No Document Context):")
    print("=" * 70)
    print(ask_without_rag(ai_client, question))

    # 3. Run With RAG
    print("\n" + "=" * 70)
    print("[3] WITH RAG (Grounded in Retrieved Chunks):")
    print("=" * 70)
    print(ask_with_rag(ai_client, question, chunks))
    print("=" * 70)


if __name__ == "__main__":
    main()