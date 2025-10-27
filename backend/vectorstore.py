import os
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from backend.embeddings_model import get_embeddings

load_dotenv()

def get_vectorstore(index_name="semanticsearchengine"):
    # Initialize Pinecone client (no need for environment)
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    embeddings = get_embeddings()

    # Create the index if it doesn't exist
    if index_name not in [index.name for index in pc.list_indexes()]:
        pc.create_index(
            name=index_name,
            dimension=384,  # must match your embedding dimension
            metric="cosine",  # default metric (optional)
            spec=ServerlessSpec(cloud="aws", region="us-east-1")  # choose your cloud/region
        )

    # Get the index
    index = pc.Index(index_name)

    # Create vectorstore
    vectorstore = PineconeVectorStore(index=index, embedding=embeddings ,text_key="text" )

    return vectorstore
