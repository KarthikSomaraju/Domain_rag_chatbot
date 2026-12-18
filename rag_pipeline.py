import os
import time
from langchain_groq import ChatGroq
from prompt import SYSTEM_PROMPT, USER_TEMPLATE, NOT_FOUND_MESSAGE
from vector_store import retrieve


PREFERRED_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]


def pick_model(key):
    """Ask Groq which models this key can use, so a retired model name never breaks the app."""
    if os.getenv("GROQ_MODEL"):
        return os.getenv("GROQ_MODEL")
    import requests
    r = requests.get("https://api.groq.com/openai/v1/models",
                     headers={"Authorization": f"Bearer {key}"}, timeout=20)
    r.raise_for_status()
    available = {m["id"] for m in r.json()["data"]}
    for name in PREFERRED_MODELS:
        if name in available:
            return name
    chat = sorted(i for i in available if not any(x in i for x in ["whisper", "tts", "guard", "compound", "orpheus"]))
    if not chat:
        raise RuntimeError("No usable chat model found for this Groq key")
    return chat[0]


def get_llm():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")
    model = pick_model(key)
    print("Using Groq model:", model)
    return ChatGroq(model=model, temperature=0, api_key=key)


def format_context(results):
    blocks = []
    for doc, _ in results:
        blocks.append(f"[Source: {doc.metadata['source']} | Page: {doc.metadata['page']}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def answer_question(store, question, llm, k=4):
    start = time.time()
    results = retrieve(store, question, k=k)
    retrieved = [
        {"source": d.metadata["source"], "page": d.metadata["page"],
         "score": round(float(s), 3), "snippet": d.page_content[:300]}
        for d, s in results
    ]
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", USER_TEMPLATE.format(context=format_context(results), question=question)),
    ]
    answer = llm.invoke(messages).content.strip()
    refused = NOT_FOUND_MESSAGE.lower().rstrip(".") in answer.lower()
    return {"answer": answer, "sources": [] if refused else retrieved, "retrieved": retrieved,
            "time": round(time.time() - start, 2)}
