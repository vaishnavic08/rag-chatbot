import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("🤖 RAG Chatbot")
st.write("Upload a PDF and ask questions. Answers come only from your document.")

api_key = os.getenv("OPENAI_API_KEY") or st.sidebar.text_input("OpenAI API Key", type="password")
uploaded = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded and api_key:
    if "vectorstore" not in st.session_state or st.session_state.get("file_name") != uploaded.name:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.getvalue())
            path = tmp.name
        docs = PyPDFLoader(path).load()
        chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
        embeddings = OpenAIEmbeddings(api_key=api_key)
        st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
        st.session_state.file_name = uploaded.name
        st.success(f"Indexed {len(chunks)} chunks from {uploaded.name}")

    question = st.text_input("Ask a question from the PDF")
    if question:
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
        prompt = ChatPromptTemplate.from_template(
            "Answer only from the context. If not found, say: I don't know from this document.\n\nContext:\n{context}\n\nQuestion: {question}"
        )
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key)
        chain = (
            {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)), "question": RunnablePassthrough()}
            | prompt | llm | StrOutputParser()
        )
        st.write(chain.invoke(question))
elif uploaded and not api_key:
    st.warning("Add OPENAI_API_KEY in .env or paste it in the sidebar.")
