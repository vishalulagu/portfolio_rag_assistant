import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Provider & Model Config
BASE_URL = os.getenv("BASE_URL")
API_KEY = os.getenv("API_KEY")
MODEL = os.getenv("MODEL")

# Server & CORS Config
PORT = int(os.getenv("PORT", "30373"))
_default_origins = [
    "https://vishalportfolio-ashy.vercel.app",
    "http://localhost:3000",
    "http://localhost:5173",
]
_env_origins = os.getenv("ALLOWED_ORIGINS", "")
ALLOWED_ORIGINS = (
    [origin.strip() for origin in _env_origins.split(",") if origin.strip()]
    or _default_origins
)

# Chunking Config
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Paths Config
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CHROMA_DIR = ROOT_DIR / "chroma_db"

# Ensure data and chroma directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
