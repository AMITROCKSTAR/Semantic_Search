from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

def get_llm():
    """Return Groq Llama-3 LLM as Langchain-compatible model"""

    return ChatGroq(model="llama3-8b-versatile",temperature=0.2)