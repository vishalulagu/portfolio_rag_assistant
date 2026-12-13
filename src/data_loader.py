from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR


def load_data() -> List[Document]:
    """Load all .txt files directly from DATA_DIR."""
    txt_files = sorted(DATA_DIR.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(
            f"No .txt data files found in {DATA_DIR}. Cannot build vector index."
        )

    documents: List[Document] = []
    for file_path in txt_files:
        content = file_path.read_text(encoding="utf-8").strip()
        if content:
            documents.append(
                Document(page_content=content, metadata={"source_file": file_path.name})
            )

    if not documents:
        raise ValueError(
            f"All .txt files in {DATA_DIR} are empty. Cannot build vector index."
        )

    return documents


def split_doc() -> List[Document]:
    """Load documents and split them into chunks using RecursiveCharacterTextSplitter."""
    raw_docs = load_data()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    return text_splitter.split_documents(raw_docs)
