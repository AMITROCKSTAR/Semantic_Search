
from backend.groq_llm import get_llm
from backend.vectorstore import get_vectorstore
from langchain_core.runnables import RunnablePassthrough

from langchain_core.prompts import ChatPromptTemplate 
def create_qa_chain():
    """Set up the Rag pipeline using LangChain"""

    llm = get_llm()
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k":3})
    # 3️⃣ Create a prompt template
    prompt = ChatPromptTemplate.from_template("""
    You are a helpful AI assistant. Use the following retrieved context
    to answer the question concisely.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    # 4️⃣ Define the chain
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    return chain