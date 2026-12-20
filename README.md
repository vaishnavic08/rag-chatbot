# RAG Chatbot

A Generative AI project that lets users upload a PDF and ask questions. Answers are generated only from the uploaded document using Retrieval-Augmented Generation (RAG).

## Tech Stack
Python, LangChain, OpenAI Embeddings, FAISS, GPT-4o-mini, Streamlit

## Flow
PDF → Text extraction → Chunking (1000 chars, 200 overlap) → Embeddings → FAISS vector store → Similarity search (top 4 chunks) → Prompt with context → LLM answer

## Run
```bash
pip install -r requirements.txt
```
Create `.env`:
```
OPENAI_API_KEY=your_key_here
```
Then:
```bash
streamlit run app.py
```

## Interview Explanation
"I built a RAG chatbot where users upload a PDF. I split the document into chunks, convert them into embeddings, and store them in FAISS. When a user asks a question, I retrieve the most relevant chunks and pass them as context to the LLM, so answers stay grounded in the document and hallucination is reduced."
