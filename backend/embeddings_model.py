from sentence_transformers import SentenceTransformer

def get_embeddings():
    return SentenceTransformer("all-MiniLM-L6-V2")
