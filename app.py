import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from document_loader import load_pdf, chunk_documents, MAX_MB
from vector_store import get_embeddings, build_store, save_store
from rag_pipeline import get_llm, answer_question
from prompt import DISCLAIMER

load_dotenv()
st.set_page_config(page_title="Domain RAG Chatbot", page_icon="📄")
st.title("📄 Domain-Specific RAG Chatbot")
st.caption(DISCLAIMER)


@st.cache_resource(show_spinner="Loading embedding model...")
def cached_embeddings():
    return get_embeddings()


@st.cache_resource
def cached_llm():
    return get_llm()


for key, default in [("store", None), ("messages", []), ("doc_names", []), ("uploader_key", 0)]:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True,
                             key=f"uploader_{st.session_state.uploader_key}")
    if files:
        for f in files:
            st.write(f"• {f.name}")
    if st.button("Process Documents", disabled=not files):
        docs, errors = [], []
        for f in files:
            if f.size > MAX_MB * 1024 * 1024:
                errors.append(f"{f.name}: larger than {MAX_MB} MB")
                continue
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(f.getbuffer())
                path = tmp.name
            try:
                docs.extend(load_pdf(path, display_name=f.name))
            except Exception as e:
                errors.append(f"{f.name}: {e}")
            finally:
                os.remove(path)
        for e in errors:
            st.warning(e)
        if docs:
            with st.spinner("Indexing..."):
                chunks = chunk_documents(docs)
                st.session_state.store = build_store(chunks, cached_embeddings())
                save_store(st.session_state.store)
                st.session_state.doc_names = [f.name for f in files]
            st.success(f"Indexed {len(docs)} pages into {len(chunks)} chunks.")
        else:
            st.error("No extractable text found (scanned PDFs need OCR).")
    if st.session_state.doc_names:
        st.info("Active: " + ", ".join(st.session_state.doc_names))
    if st.button("Clear / Replace Documents"):
        st.session_state.store = None
        st.session_state.doc_names = []
        st.session_state.messages = []
        st.session_state.uploader_key += 1
        st.rerun()
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"**{s['source']}**, page {s['page']} (similarity {s['score']})")
                    st.caption(s["snippet"])

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if st.session_state.store is None:
            reply, sources = "Please upload and process at least one PDF first.", []
        else:
            try:
                out = answer_question(st.session_state.store, question, cached_llm())
                reply, sources = out["answer"], out["sources"]
            except Exception as e:
                reply, sources = f"Error: {e}", []
        st.markdown(reply)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**{s['source']}**, page {s['page']} (similarity {s['score']})")
                    st.caption(s["snippet"])
    st.session_state.messages.append({"role": "assistant", "content": reply, "sources": sources})
