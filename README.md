# Local RAG Document Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to upload local documents and ask questions about their content. It uses **ChromaDB** for vector storage, **Google Gemini** for AI-powered answer generation, and **Streamlit** for an interactive user interface.

## 🚀 Project Overview

The Local RAG Document Assistant retrieves relevant information from uploaded documents and generates answers based on the retrieved context.

Instead of relying only on the language model's general knowledge, the application uses document retrieval to provide context-based responses.

## ✨ Key Features

- **Document Ingestion:** Processes PDF, Markdown, and TXT files.
- **Text Chunking:** Splits documents into smaller, overlapping chunks for effective retrieval.
- **Vector Database:** Stores document chunks in a persistent ChromaDB collection.
- **Semantic Search:** Retrieves relevant document content based on user questions.
- **AI-Powered Answers:** Uses Google Gemini to generate context-grounded responses.
- **Document Upload:** Upload and process new documents directly through the Streamlit interface.
- **Source References:** Displays the source documents used to generate answers.
- **Persistent Storage:** Maintains indexed document data using ChromaDB.

## 🛠️ Technologies Used

- Python
- Streamlit
- ChromaDB
- Google Gemini API
- LangChain Text Splitters
- PyPDF

## ⚙️ How It Works

1. **Document Upload:** Users upload PDF, Markdown, or TXT documents.
2. **Text Extraction:** The ingestion pipeline extracts text from the uploaded documents.
3. **Text Chunking:** Extracted content is divided into smaller overlapping chunks.
4. **Vector Storage:** Document chunks are stored in a persistent ChromaDB collection.
5. **Question Retrieval:** The application searches the database for relevant content.
6. **Answer Generation:** Google Gemini generates an answer using the retrieved context.
7. **Source Display:** Relevant source documents are displayed alongside the answer.

## 📂 Project Structure

```text
local-rag-system/
│
├── data/                  # Documents used for ingestion
├── chroma_db/             # Persistent ChromaDB storage
├── app.py                 # Streamlit application
├── ingest.py              # Document ingestion pipeline
├── query.py               # Retrieval and query testing
├── requirements.txt       # Project dependencies
├── README.md              # Project documentation
└── .gitignore             # Git ignored files
```

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mpavilatha2005-jpg/local-rag-system.git
cd local-rag-system
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API Key

Set your Gemini API key in PowerShell:

```powershell
$env:GEMINI_API_KEY="your-api-key"
```

Replace `your-api-key` with your actual API key. Do not upload your API key to GitHub.

### 5. Ingest Documents

```bash
python ingest.py
```

This processes the supported documents in the `data` folder and stores their chunks in ChromaDB.

### 6. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## 📸 Application Screenshots

Screenshots of the application will be added here.

## 🔮 Future Improvements

- Improve retrieval accuracy and relevance.
- Add support for additional document formats.
- Enhance document management and deletion functionality.
- Improve the user interface and experience.
- Add conversation history.

## 👩‍💻 Author

**M. Pavilatha**

GitHub: [mpavilatha2005-jpg](https://github.com/mpavilatha2005-jpg)