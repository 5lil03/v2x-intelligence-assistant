import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()
LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0, timeout=60, max_retries=1)
print(LLM_MODEL, "->", llm.invoke("Reply with only: OK").text)

emb = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
print("Embedding dimension:", len(emb.embed_query("V2X communication")))