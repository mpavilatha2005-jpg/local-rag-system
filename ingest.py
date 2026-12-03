import os
import glob
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

DATA_DIR = "./data"
DB_DIR = "./chroma_db"
COLLECTION_NAME = "knowledge_base"


def load_documents():
    docs = []
    for path in sorted(glob.glob(f"{DATA_DIR}/**/*", recursive=True)):
        if os.path.isdir(path):
            continue
        ext = os.path.splitext(path)[1].lower()
        content = ""
        if ext == ".pdf":
            reader = PdfReader(path)
            content = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif ext in {".md", ".txt"}:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
        if content.strip():
            docs.append({"source": os.path.basename(path), "text": content})
    return docs


def main():
    docs = load_documents()
    print(f"Loaded {len(docs)} file(s) from {DATA_DIR}.")

    # Split into ~500-char chunks with 100-char overlap so concepts stay connected across splits
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )

    chunks, metadatas, ids = [], [], []
    for doc in docs:
        doc_chunks = splitter.split_text(doc["text"])
        for idx, text in enumerate(doc_chunks):
            chunks.append(text)
            metadatas.append({"source": doc["source"], "chunk_index": idx})
            ids.append(f"{doc['source']}_chunk_{idx}")

    print(f"Split into {len(chunks)} overlapping chunks.")
    print(f"\n--- Sample Overlap Check (Chunks 0 & 1 of {metadatas[0]['source']}) ---")
    print(f"[Chunk 0]: {chunks[0]}\n")
    print(f"[Chunk 1]: {chunks[1]}\n----------------------------------------------------\n")

    # Save into local ChromaDB (downloads/uses local all-MiniLM-L6-v2 embedding model automatically)
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(documents=chunks, metadatas=metadatas, ids=ids)
    print(f"Saved {collection.count()} embedded chunks to '{DB_DIR}'.\n")

    # Step 4 Quick Test: Verify retrieval returns the exact relevant chunk
    test_query = "Which cluster handles shard 7500 and what is its failover?"
    print(f"Testing Retrieval Query: '{test_query}'")
    results = collection.query(query_texts=[test_query], n_results=2)

    for i, (doc, meta, dist) in enumerate(
        zip(results["documents"][0], results["metadatas"][0], results["distances"][0]), 1
    ):
        print(f"  Match #{i} | File: {meta['source']} (Chunk {meta['chunk_index']}) | Similarity: {round(1 - dist, 4)}")
        print(f"  Text: {doc.strip()}\n")


if __name__ == "__main__":
    main()