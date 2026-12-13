import hashlib
import threading
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from src.config import CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR
from src.data_loader import split_doc

COLLECTION_NAME = "users-rag-data"
HASH_FILE = CHROMA_DIR / ".data_hash"

_embeddings = None
_vectorstore = None
_lock = threading.Lock()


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


def _compute_data_hash() -> str:
    """Compute a deterministic hash of data/*.txt files and chunking settings."""
    txt_files = sorted(DATA_DIR.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(
            f"No .txt data files found in {DATA_DIR}. Cannot build vector index."
        )

    hasher = hashlib.sha256()
    hasher.update(f"chunk_size={CHUNK_SIZE};chunk_overlap={CHUNK_OVERLAP}\n".encode("utf-8"))
    has_content = False
    for file_path in txt_files:
        raw_bytes = file_path.read_bytes()
        if raw_bytes.strip():
            has_content = True
        hasher.update(file_path.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(raw_bytes)
        hasher.update(b"\0")

    if not has_content:
        raise ValueError(
            f"All .txt files in {DATA_DIR} are empty. Cannot build vector index."
        )

    return hasher.hexdigest()


def _build_collection(data_hash: str, store: Chroma | None = None) -> Chroma:
    """(Re)build the Chroma vectorstore from all data/*.txt files and record data hash."""
    global _vectorstore
    docs = split_doc()
    embeddings = get_embeddings()
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    if store is None:
        store = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME,
        )
    store.reset_collection()
    store.add_documents(docs)
    HASH_FILE.write_text(data_hash, encoding="utf-8")
    _vectorstore = store
    return _vectorstore


def build_vectorstore() -> Chroma:
    """Force-(re)build the Chroma vectorstore from all data/*.txt files."""
    with _lock:
        data_hash = _compute_data_hash()
        return _build_collection(data_hash)


def get_vectorstore(force_reindex: bool = False) -> Chroma:
    """Return cached vectorstore, reuse existing index if data hash matches, or rebuild."""
    global _vectorstore
    if _vectorstore is not None and not force_reindex:
        return _vectorstore

    with _lock:
        if _vectorstore is not None and not force_reindex:
            return _vectorstore

        data_hash = _compute_data_hash()
        if force_reindex:
            return _build_collection(data_hash)

        embeddings = get_embeddings()
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        store = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME,
        )

        stored_hash = (
            HASH_FILE.read_text(encoding="utf-8").strip()
            if HASH_FILE.exists()
            else None
        )
        if store._collection.count() > 0 and stored_hash == data_hash:
            _vectorstore = store
            return _vectorstore

        return _build_collection(data_hash, store=store)


def get_retriever(k: int = 4) -> VectorStoreRetriever:
    """Return a similarity-search RAG retriever."""
    vectorstore = get_vectorstore()
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
