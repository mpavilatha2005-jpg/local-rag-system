import os
import re
import subprocess
import sys
import streamlit as st
import chromadb
from google import genai
from google.genai import types

# Configuration
DB_DIR = "./chroma_db"
COLLECTION_NAME = "knowledge_base"
MODEL_ID = "gemini-3.5-flash-lite"


# Page configuration
st.set_page_config(
    page_title="Local RAG Assistant",
    page_icon="📚",
    layout="wide"
)


# Connect to ChromaDB
# Connect to ChromaDB
@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_collection(name=COLLECTION_NAME)


# Retrieve relevant document chunks
def retrieve_chunks(question, top_k=3):
    collection = get_collection()

    shard_match = re.search(r"\bshards?\s+(\d+)", question.lower())

    if shard_match:
        shard_number = int(shard_match.group(1))

        results = collection.get(
            where_document={"$contains": "Handles shards"},
            include=["documents", "metadatas"]
        )

        for doc, meta in zip(results["documents"], results["metadatas"]):
            range_match = re.search(
                r"Handles shards\s+(\d+)\s+to\s+(\d+)",
                doc,
                re.IGNORECASE
            )

            if range_match:
                start = int(range_match.group(1))
                end = int(range_match.group(2))

                if start <= shard_number <= end:
                    return [{
                        "source": meta["source"],
                        "chunk_index": meta["chunk_index"],
                        "similarity": 1.0,
                        "text": doc
                    }]

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []
    seen_content = set()

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        # Normalize text to identify duplicate chunks
        normalized_text = " ".join(doc.lower().split())

        if normalized_text in seen_content:
            continue

        seen_content.add(normalized_text)

        retrieved.append({
            "source": meta["source"],
            "chunk_index": meta["chunk_index"],
            "similarity": round(1 - dist, 4),
            "text": doc
        })

    return retrieved


# Generate an answer using Gemini and retrieved documents
def generate_answer(question, chunks):

    client = genai.Client()

    context_text = "\n\n---\n\n".join(
        f"Source: {chunk['source']}\n{chunk['text']}"
        for chunk in chunks
    )

    system_instruction = (
        "You are a precise technical assistant. "
        "Answer the user's question ONLY using the provided document context. "
        "Do not use outside knowledge or invent information. "
        "Cite the source filename in your answer. "
        "If the answer is not available in the context, say: "
        "'I cannot answer this based on the provided documents.'"
    )

    prompt = f"""
DOCUMENT CONTEXT:

{context_text}

USER QUESTION:

{question}

Provide a clear and accurate answer based only on the document context.
"""

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1
        )
    )

    return response.text


# Main application interface
st.title("📚 Local RAG Document Assistant")

st.write(
    "Ask questions and get answers grounded in your documents."
)

st.divider()


# Sidebar
with st.sidebar:

    st.header("⚙️ Settings")

    try:
        collection = get_collection()
        st.metric(
            "Total Document Chunks",
            collection.count()
        )

    except Exception as e:
        st.error(f"Database connection error: {e}")
        st.stop()

    st.info(
        "This application retrieves relevant information "
        "from your local documents using ChromaDB and Gemini."
    )
    st.divider()

    st.subheader("📤 Upload Documents")

    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "md", "txt"],
        help="Supported formats: PDF, Markdown and TXT"
    )

    if uploaded_file is not None:

        if st.button("Process Document"):

            file_path = os.path.join(
                "data",
                os.path.basename(uploaded_file.name)
            )

            if os.path.exists(file_path):
                st.warning(
                    "A file with this name already exists. "
                    "Please rename your document and upload again."
                )

            else:
                try:
                    os.makedirs("data", exist_ok=True)

                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getvalue())

                    with st.spinner("Processing your document..."):

                        result = subprocess.run(
                            [sys.executable, "ingest.py"],
                            capture_output=True,
                            text=True
                        )

                    if result.returncode == 0:
                        st.success("Document uploaded and indexed successfully!")
                        st.code(result.stdout)
                        st.rerun()

                    else:
                        st.error("Document processing failed.")
                        st.code(result.stderr)

                except Exception as e:
                    st.error(f"Upload error: {e}")

# Check API key
if not os.environ.get("GEMINI_API_KEY"):

    st.error(
        "Gemini API key is missing. "
        "Please configure GEMINI_API_KEY in PowerShell."
    )

    st.stop()


# Question input
question = st.text_input(
    "Enter your question:",
    placeholder="Example: Which cluster handles shards 7000 to 7999?"
)


# Ask button
if st.button("🔍 Ask Question", type="primary"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner("Searching documents and generating answer..."):

            try:

                # Retrieve relevant information
                chunks = retrieve_chunks(question)

                if not chunks:

                    st.warning(
                        "No relevant information found in your documents."
                    )

                else:

                    # Generate grounded answer
                    answer = generate_answer(question, chunks)

                    st.subheader("💡 Answer")

                    st.write(answer)

                    # Display retrieved sources
                    st.subheader("📄 Retrieved Sources")

                    for index, chunk in enumerate(chunks, 1):                    

                                                # Extract all section headings
                        headings = re.findall(
                            r"^##\s+(.+)$",
                            chunk["text"],
                            re.MULTILINE
                        )

                        section_name = (
                            headings[-1]
                            if headings
                            else "Document Content"
                        )

                        with st.expander(
                            f"📄 {index}. {section_name}",
                            expanded=True
                        ):

                            st.caption(
                                f"Source: {chunk['source']}"
                            )

                            st.caption(
                                f"Similarity Score: {chunk['similarity']}"
                            )

                            st.divider()

                            st.write(chunk["text"])

            except Exception as e:

                st.error(f"An error occurred: {e}")