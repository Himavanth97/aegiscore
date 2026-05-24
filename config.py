"""
AegisCore Configuration Module
Validates environment configurations, initializes local directories, and exports key global paths.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional
from dotenv import load_dotenv

# Resolve project directories dynamically
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DB_DIR = DATA_DIR / "chroma_db"

# Ensure crucial data paths exist locally
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)

# Load environment variables from .env if present
load_dotenv(dotenv_path=BASE_DIR / ".env")

class ConfigError(Exception):
    """Custom exception raised for missing critical runtime configuration parameters."""
    pass

def validate_environment() -> Dict[str, Any]:
    """
    Scans environment configuration parameters and validates credentials.
    Returns metadata outlining the configuration diagnostic status.
    """
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    
    # We require at least one provider to function
    has_gemini = bool(gemini_key and gemini_key.strip())
    has_openai = bool(openai_key and openai_key.strip())
    
    if not (has_gemini or has_openai):
        # We don't crash immediately so the Streamlit UI can render custom alert banners
        # instructing the developer how to inject keys inside the web dashboard.
        status = "INCOMPLETE"
    else:
        status = "READY"
        
    return {
        "status": status,
        "has_gemini": has_gemini,
        "has_openai": has_openai,
        "chroma_db_path": str(CHROMA_DB_DIR),
        "data_path": str(DATA_DIR),
        "active_provider": "google" if has_gemini else "openai"
    }

# Dynamic operational configuration parameters
ENV_DIAGNOSTICS = validate_environment()

CHROMA_DB_PATH = ENV_DIAGNOSTICS["chroma_db_path"]
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Model choices
DEFAULT_GEMINI_MODEL = "gemini-1.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
