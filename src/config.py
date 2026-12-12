import os
from pathlib import Path
from dotenv import load_dotenv 

load_dotenv()

# Provider & Model Config
BASE_URL = os.getenv("BASE_URL")
API_KEY = os.getenv("API_KEY")
MODEL = os.getenv("MODEL")

# Embeddings Config
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Paths Config
ROOT_DIR = Path(__file__).resolve().parent.parent
INBOX_DATA_DIR = ROOT_DIR / "data\\inbox" 
PROCESSED_DATA_DIR = ROOT_DIR / "data\\processed"
CHROMA_DIR = ROOT_DIR / "chroma_db"

# Ensure data and chroma directories exist
INBOX_DATA_DIR.mkdir(exist_ok=True)
PROCESSED_DATA_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)
