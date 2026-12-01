import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from huggingface_hub import InferenceClient
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()


print("Tracing:", os.getenv("LANGSMITH_TRACING"))
print("API key:", bool(os.getenv("LANGSMITH_API_KEY")))
print("Project:", os.getenv("LANGSMITH_PROJECT"))


PDF_PATH = "LangSmith/AI_Engineering.pdf"

# LOADING THE PDF
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()  # one Document per page


#2 Chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
splits = splitter.split_documents(docs)

#3 Embed + Index
#emb = OpenAIEmbeddings(model="text-embedding-3-small")
emb = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
)
vs = FAISS.from_documents(splits,emb)
retriever = vs.as_retriever(search_type='similarity',search_kwargs={"k":4})

#4 Prompt 
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])


llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})

chain = parallel | prompt | llm | StrOutputParser()



print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
q = input("\nQ: ")
ans = chain.invoke(q.strip())
print("\nA:", ans)