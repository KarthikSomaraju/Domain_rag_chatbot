# Domain-Specific RAG Chatbot for PDF Question Answering

Upload PDFs (policies, manuals, notes) and ask questions. Answers are generated **only** from retrieved passages and show the source document and page number.

##App link: 
https://karthik-rag-chatbot.streamlit.app/

## Architecture
PDF -> pypdf (per page + metadata) -> LangChain splitter (800/120) -> all-MiniLM-L6-v2 embeddings -> FAISS -> top-k retrieval -> Groq LLM with strict prompt -> answer + sources. See `architecture.png`.

## Setup
```bash
git clone <your-repo-url> && cd domain_rag_chatbot
pip install -r requirements.txt
cp .env.example .env   # add your GROQ_API_KEY (never commit .env)
streamlit run app.py
```

## Usage
1. Upload one or more PDFs in the sidebar (PDF only, max 10 MB each).
2. Click **Process Documents**.
3. Ask questions in the chat box; expand **Sources** under each answer.
4. Use **Clear Chat** or **Clear / Replace Documents** to reset.

## Deployment (Streamlit Community Cloud)
Push this folder to GitHub, open share.streamlit.io, choose the repo and `app.py`, and add `GROQ_API_KEY` under Settings → Secrets. The resulting URL is the shareable project link.

## Testing
`tests/test_questions.csv` holds 20 questions on the two sample PDFs (16 answerable, 4 unavailable, including one prompt-injection attempt). Results from my run:

| Measure | Result |
|---|---|
| Retrieval accuracy (expected page in top 4) | 100% |
| Answer correctness (answerable questions) | 94% |
| Refusal quality (unavailable questions) | 100% |
| Average response time | about 5 s |

The sample documents are short and clearly written, so real documents will be harder. Re-run the notebook to regenerate the evaluation table.

## Project structure
```
domain_rag_chatbot/
|-- app.py              Streamlit interface
|-- rag_pipeline.py     retrieval + grounded answer
|-- document_loader.py  PDF validation, extraction, chunking
|-- vector_store.py     embeddings + FAISS
|-- prompt.py           guardrail prompt
|-- documents/          sample PDFs (Policy.pdf, Handbook.pdf)
|-- tests/              test_questions.csv
|-- .streamlit/         config.toml (10 MB upload limit)
|-- Domain_RAG_Chatbot.ipynb  Colab notebook
```

## Responsible AI
API keys stay in `.env`; strict context-only prompt with refusal message; instructions inside documents are ignored; file type/size limits; users are told to verify high-stakes information. Scanned PDFs need OCR (not included).
