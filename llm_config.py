import os

from dotenv import load_dotenv

from langchain_openrouter import ChatOpenRouter
from langchain_groq import ChatGroq


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv(override=True)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ==========================================
# 2. VALIDATE API KEYS
# ==========================================

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")


# ==========================================
# 3. OPENROUTER MODEL
# ==========================================

openrouter_llm = ChatOpenRouter(
    model="openrouter/free",
    api_key=OPENROUTER_API_KEY,
    max_retries=1
)


# ==========================================
# 4. GROQ MODEL
# ==========================================

groq_llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY,
    temperature=0,
    max_retries=1
)


# ==========================================
# 5. MODEL ROUTER
# ==========================================

def get_llm(task: str):

    task = task.lower().strip()

    if task in ["chat", "research", "general", "analysis"]:
        return openrouter_llm

    elif task in ["document", "pdf", "file_analysis"]:
        return groq_llm

    else:
        raise ValueError(f"Unknown task type: {task}")


print("OpenRouter and Groq configurations loaded.")