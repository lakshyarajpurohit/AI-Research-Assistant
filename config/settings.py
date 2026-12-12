"""
config/settings.py — FINAL
Simple model names — no double spaces, no special characters that cause mismatch.
"""
import os
from dotenv import load_dotenv
load_dotenv()

GROQ_API_KEY   = os.getenv("GROQ_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

MODELS = {
    "GPT-OSS 120B (Groq)": {
        "provider": "groq",
        "model_id": "openai/gpt-oss-120b",
        "context_window": 131072,
        "cost_per_1m_input": 0.15,
        "cost_per_1m_output": 0.60,
        "free_tier": True,
    },
    "GPT-OSS 20B (Groq)": {
        "provider": "groq",
        "model_id": "openai/gpt-oss-20b",
        "context_window": 131072,
        "cost_per_1m_input": 0.075,
        "cost_per_1m_output": 0.30,
        "free_tier": True,
    },
    "Qwen 3.8 27B (Groq)": {
        "provider": "groq",
        "model_id": "qwen/qwen3.8-27b",
        "context_window": 131072,
        "cost_per_1m_input": 0.29,
        "cost_per_1m_output": 0.59,
        "free_tier": True,
    },
}

DEFAULT_MODEL = "GPT-OSS 120B (Groq)"

CHUNK_SIZE        = 1000
CHUNK_OVERLAP     = 150
TOP_K_RETRIEVAL   = 6
EMBEDDING_MODEL   = "all-MiniLM-L6-v2"

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/vectorstore")
UPLOAD_DIR         = os.getenv("UPLOAD_DIR", "./data/uploads")

MAX_RESEARCH_ITERATIONS = 3
MAX_WEB_RESULTS         = 5