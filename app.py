# Building Code Helper RAG App
# Retrieval-Augmented Generation for Building Codes and Regulations
# ====================================================================

import streamlit as st
import os
import tempfile

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma


st.set_page_config(
    page_title="Building Code Helper",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🏗️ Building Code Helper")
st.caption("A RAG-powered assistant for building codes, regulations, and construction standards using Streamlit and LangChain.")


if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None


st.sidebar.header("📁 Upload Documents")
api_key = st.sidebar.text_input("Enter your Google API Key", type="password")
uploaded_files = st.sidebar.file_uploader("Upload PDF files (Building Codes, Regulations, etc.)", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    st.sidebar.success(f"✅ {len(uploaded_files)} file(s) uploaded")

col1, col2 = st.sidebar.columns(2)
with col1:
    process_btn = st.button("Process Documents", type="primary")
with col2:
    if st.button("Clear All"):
        st.session_state.messages = []
        st.session_state.vectorstore = None
        st.success("✅ Cleared!")
        st.rerun()


if process_btn and uploaded_files and api_key:
    with st.spinner("⏳ Processing documents..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(uploaded_files[0].getvalue())
            temp_file_path = temp_file.name

        loader = PyPDFLoader(temp_file_path)
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(pages)
        st.info(f"📄 {len(pages)} pages → {len(chunks)} chunks")

        doc_embeddings = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            google_api_key=api_key,
            task_type="RETRIEVAL_DOCUMENT"
        )

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=doc_embeddings,
            collection_name="building_code_docs"
        )

        st.session_state.vectorstore = vectorstore
        st.session_state.api_key = api_key
        st.success(f"✅ Documents processed! {vectorstore._collection.count()} chunks stored")
        os.unlink(temp_file_path)

elif process_btn:
    if not api_key:
        st.sidebar.warning("⚠️ Please enter your Google API Key!")
    if not uploaded_files:
        st.sidebar.warning("⚠️ Please upload at least one PDF file!")


for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])


if prompt := st.chat_input("Ask questions about building codes and regulations..."):
    if "vectorstore" not in st.session_state or "api_key" not in st.session_state:
        st.warning("⚠️ Please upload and process documents first!")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("⏳ Thinking..."):
            query_embeddings = GoogleGenerativeAIEmbeddings(
                model="gemini-embedding-001",
                google_api_key=st.session_state.api_key,
                task_type="RETRIEVAL_QUERY"
            )
            query_vector = query_embeddings.embed_documents([prompt])[0]

            docs = st.session_state.vectorstore.similarity_search_by_vector(query_vector, k=3)
            context = "\n\n".join([doc.page_content for doc in docs])

            llm = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash",
                google_api_key=st.session_state.api_key,
                temperature=0.3
            )

            full_prompt = f"""You are a helpful Building Code Assistant. Use the following context to answer the question about building codes, regulations, and construction standards. If you cannot find the answer in the context, say so.

Question: {prompt}

Context:
{context}

Answer:"""

            response = llm.invoke(full_prompt)

            if isinstance(response.content, list):
                answer = "".join(
                    [c.get("text", "") if isinstance(c, dict) else str(c) for c in response.content]
                ).strip()
            else:
                answer = response.content.strip()

            st.markdown(answer)

            with st.expander("📚 Source Documents"):
                for i, doc in enumerate(docs, 1):
                    source = doc.metadata.get('source', 'Unknown Source')
                    page = doc.metadata.get('page', 'N/A')
                    st.markdown(f"**Source {i}:** {source} - Page {page}")
                    st.markdown(f"```{doc.page_content[:250]}...```")

            st.session_state.messages.append({"role": "assistant", "content": answer})