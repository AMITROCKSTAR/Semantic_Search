from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import TextLoader

def load_and_split(file_path):
    """Load text file and split into manageable chunks"""

    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 400 , chunk_overlap = 50)
    chunks = text_splitter.split_documents(documents)

    return chunks