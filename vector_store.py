from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH = "vector_store/saved_index"


def get_embeddings():
    # normalized vectors: L2 distance on them maps directly to cosine similarity
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL, encode_kwargs={"normalize_embeddings": True})


def build_store(chunks, embeddings):
    return FAISS.from_documents(chunks, embeddings)


def save_store(store, path=INDEX_PATH):
    store.save_local(path)


def load_store(embeddings, path=INDEX_PATH):
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)


def retrieve(store, question, k=4):
    """Returns [(Document, cosine_similarity)] sorted best first."""
    results = store.similarity_search_with_score(question, k=k)
    # FAISS returns squared L2 distance; for unit vectors cosine = 1 - d/2
    return [(doc, 1 - dist / 2) for doc, dist in results]
