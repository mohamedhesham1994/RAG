# Building Code Helper RAG App

A Retrieval-Augmented Generation (RAG) application for building codes, regulations, and construction standards using Streamlit and Google Gemini AI.

## Features

- Upload PDF documents (building codes, regulations, standards)
- Automatic document processing and chunking
- Semantic search using Google Gemini embeddings
- Chat interface to ask questions about your documents
- Source citations from retrieved documents

## Prerequisites

- Python 3.9 or higher
- Google API Key (get it from [Google AI Studio](https://aistudio.google.com/app/apikey))

## Installation

1. **Clone the repository:**
```bash
git clone https://github.com/mohamedhesham1994/RAG.git
cd RAG
```

2. **Create a virtual environment (optional but recommended):**
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables:**

Copy the example environment file:
```bash
copy .env.example .env
```

Edit `.env` and add your Google API Key:
```
GOOGLE_API_KEY=your_api_key_here
```

Or enter it directly in the app.

## Usage

1. **Run the Streamlit app:**
```bash
streamlit run app.py
```

2. **Open your browser:**
The app will open at `http://localhost:8501`

3. **Using the app:**
   - Enter your Google API Key in the sidebar
   - Upload PDF documents (building codes, regulations, etc.)
   - Click "Process Documents" to index them
   - Ask questions about the documents in the chat box

## Project Structure

```
RAG/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── .env.example        # Environment variables template
```

## How It Works

1. **Document Processing:**
   - Upload PDF files
   - Split documents into chunks (1000 chars, 200 overlap)
   - Convert chunks to embeddings using Gemini

2. **Storage:**
   - Store embeddings in ChromaDB vector database

3. **Query:**
   - Convert user question to embedding
   - Find similar chunks using semantic search
   - Send question + context to Gemini LLM
   - Return answer with source citations

## Technologies Used

- **Streamlit** - Web UI framework
- **LangChain** - LLM application framework
- **Google Gemini** - Embeddings and LLM
- **ChromaDB** - Vector database
- **PyPDF** - PDF loading

## License

MIT License