from fastapi import FastAPI, UploadFile, Form
from backend.utils import load_and_split
from backend.vectorstore import get_vectorstore
from backend.chains import create_qa_chain
import os

app = FastAPI(title = "Semantic Search Engine")

@app.post("/upload/")
async def upload_doc(file:UploadFile):
    # Save the uploaded file temporarily

    file_path = f"temp_{file.filename}"
    with open(file_path, "wb") as f:
        f.write(await file.read())

    
    ## Split and embed

    chunks = load_and_split(file_path)
    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)

    os.remove(file_path)
    return {"message": f"Indexed {len(chunks)} document  chunks successfully"}

@app.post("/ask/")
async def ask_question(query:str = Form(...)):
    qa_chain = create_qa_chain()
    result = qa_chain({"query":query})
    return {
        "question":query,
        "answer":result["result"],
        "source":[doc.metadata for doc in result["source_documents"]],
    }