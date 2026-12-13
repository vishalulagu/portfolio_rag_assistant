import os 
from pathlib import Path 
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever
from src.config import EMBEDDING_MODEL, CHROMA_DIR, INBOX_DATA_DIR
from src.data_loader import split_doc
_embeddings = None
_vectorstore = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings
 

def get_vectorstore(force_reindex: bool = False) -> Chroma:
    """
    Initializes Chroma vectorstore. If vector DB exists locally, it loads it.
    Otherwise, it indexes split documents into ChromaDB.
    """
    global _vectorstore
    if _vectorstore is not None and not force_reindex:
        return _vectorstore

    embeddings = get_embeddings()
    chroma_path = str(CHROMA_DIR)

    if len(list(INBOX_DATA_DIR.glob("*.txt"))) > 0:
        # print("[VectorStore] Indexing documents into ChromaDB...")      
        docs = split_doc()
        _vectorstore = Chroma.from_documents(
            documents = docs,
            persist_directory = chroma_path,
            embedding= embeddings,
            collection_name = "users-rag-data"
        )
        # print(f"[VectorStore] Successfully indexed {len(docs)} document chunks.")

    if os.path.exists(chroma_path) and os.listdir(chroma_path) and not force_reindex:
        # print("[VectorStore] Loading existing ChromaDB collection...")
        _vectorstore = Chroma(
            persist_directory = chroma_path,
            embedding_function = embeddings,
            collection_name = "users-rag-data"
        )
    
    return _vectorstore

def get_retriever(k: int = 3) -> VectorStoreRetriever:
    """
    Returns a RAG retriever set for similarity search.
    """
    vectorstore = get_vectorstore()
    return vectorstore.as_retriever(
        search_type = "similarity",
        search_kwargs = {"k": k}
    )