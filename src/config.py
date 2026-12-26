import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def _clean_env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _int_env(name: str, default: int) -> int:
    raw = _clean_env(name)
    if raw is None:
        return default
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}.")
    return value


# Primary Provider & Model Config (e.g. Groq)
BASE_URL = _clean_env("BASE_URL")
API_KEY = _clean_env("API_KEY")
MODEL = _clean_env("MODEL")
PRIMARY_MAX_INPUT_TOKENS = _int_env("PRIMARY_MAX_INPUT_TOKENS", 7800)

# Optional Fallback Provider & Model Config (e.g. NVIDIA NIM)
# Set all three for a separate provider, or only FALLBACK_MODEL for the same provider.
FALLBACK_BASE_URL = _clean_env("FALLBACK_BASE_URL")
FALLBACK_API_KEY = _clean_env("FALLBACK_API_KEY")
FALLBACK_MODEL = _clean_env("FALLBACK_MODEL")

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
