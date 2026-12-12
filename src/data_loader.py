import shutil
from pathlib import Path 
from typing import List
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_core.documents import Document 
from langchain_text_splitters import RecursiveCharacterTextSplitter as RCTS
from src.config import INBOX_DATA_DIR,PROCESSED_DATA_DIR, CHUNK_OVERLAP, CHUNK_SIZE 


def load_data() -> List[Document]:
    """
    Loads all text files from the data directory.
    """
    documents: List[Document] =[]

    txt_files = list(INBOX_DATA_DIR.glob("*.txt"))
    
    for file_path in txt_files:
        try:
            loader = TextLoader(str(file_path), encoding="utf-8")
            loaded_docs = loader.load()
            for doc in loaded_docs:
                doc.metadata["source_file"] = file_path.name
            documents.extend(loaded_docs)
            shutil.move(str(file_path), PROCESSED_DATA_DIR)
            print(f"[{len(txt_files)} Documents Successfully Loaded]\n")
        except Exception as e:
            print(f"[Warning] Failed to load {file_path.name}: {e}")

    return documents 


def split_doc() -> List[Document]:
    """
    Loads documents and splits them into chunks using RecursiveCharacterTextSplitter.
    """
    raw_docs = load_data()
    text_splitter = RCTS(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
        separators = ["\n\n", "\n", " ", ""]
    )
    splitted_docs = text_splitter.split_documents(raw_docs)
    return splitted_docs
