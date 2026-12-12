import os
import glob
import re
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
            content = "\n".join(
                page.extract_text() or "" for page in reader.pages
            )

        elif ext in {".md", ".txt"}:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()

        if content.strip():
            docs.append({
                "source": os.path.basename(path),
                "text": content
            })

    return docs


def main():
    docs = load_documents()
    print(f"Loaded {len(docs)} file(s) from {DATA_DIR}.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )

    chunks = []
    metadatas = []
    ids = []

        # Split documents into chunks
    for doc in docs:
        doc_chunks = splitter.split_text(doc["text"])

        for index, chunk in enumerate(doc_chunks):
            chunks.append(chunk)

            metadatas.append({
                "source": doc["source"],
                "chunk_index": index
            })

            ids.append(f"{doc['source']}_chunk_{index}")

    # Store chunks in ChromaDB
    client = chromadb.PersistentClient(path=DB_DIR)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    if chunks:
        collection.upsert(
            documents=chunks,
            metadatas=metadatas,
            ids=ids
        )

    print(f"Successfully stored {len(chunks)} chunks.")
    print(f"Total chunks in database: {collection.count()}")


if __name__ == "__main__":
    main()