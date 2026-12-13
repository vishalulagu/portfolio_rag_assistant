from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from src.config import CHROMA_DIR
from src.data_loader import split_doc

COLLECTION_NAME = "users-rag-data"

_embeddings = None
_vectorstore = None


class ChromaONNXEmbeddings(Embeddings):
    """LangChain Embeddings wrapper around Chroma's built-in ONNX all-MiniLM-L6-v2 function."""

    def __init__(self) -> None:
        self._ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._ef(texts)
        return [v.tolist() if hasattr(v, "tolist") else list(v) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._ef([text])[0]
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)


def get_embeddings() -> ChromaONNXEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = ChromaONNXEmbeddings()
    return _embeddings


def build_vectorstore() -> Chroma:
    """(Re)build the Chroma vectorstore from all data/*.txt files."""
    global _vectorstore
    docs = split_doc()
    embeddings = get_embeddings()
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    store = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )
    store.reset_collection()
    store.add_documents(docs)
    _vectorstore = store
    return _vectorstore


def get_vectorstore(force_reindex: bool = False) -> Chroma:
    """Return cached vectorstore, or build it from data/*.txt on first start / force_reindex."""
    global _vectorstore
    if _vectorstore is not None and not force_reindex:
        return _vectorstore
    return build_vectorstore()


def get_retriever(k: int = 4) -> VectorStoreRetriever:
    """Return a similarity-search RAG retriever."""
    vectorstore = get_vectorstore()
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
