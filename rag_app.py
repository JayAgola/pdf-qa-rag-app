# from langchain_community.document_loaders import PyPDFLoader
# from sentence_transformers import SentenceTransformer
# from supabase import create_client
# from langchain_groq import ChatGroq
# from dotenv import load_dotenv
# import os

# load_dotenv()

# # Read values from .env
# SUPABASE_URL = os.getenv("SUPABASE_URL")
# SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY")
# embedder = SentenceTransformer('all-MiniLM-L6-v2')  # free, local
# supabase = create_client(
#     SUPABASE_URL,
#     SUPABASE_ANON_KEY
# )
# llm = ChatGroq(model="llama-3.1-8b-instant")

# # 1. Load + chunk PDF
# loader = PyPDFLoader("sample.pdf")
# docs = loader.load_and_split()

# # 2. Embed + store each chunk
# for doc in docs:
#     emb = embedder.encode(doc.page_content).tolist()
#     supabase.table("documents").insert(
#         {"content": doc.page_content, "embedding": emb}
#     ).execute()

# # 3. Answer a question
# def ask(question):
#     q_emb = embedder.encode(question).tolist()
#     # Supabase RPC for vector similarity search (set up as a function)
#     results = supabase.rpc("match_documents", {"query_embedding": q_emb, "match_count": 3}).execute()
#     context = "\n".join([r["content"] for r in results.data])
#     prompt = f"Answer using only this context:\n{context}\n\nQuestion: {question}"
#     return llm.invoke(prompt).content

# print(ask("What is this PDF about?"))


import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from supabase import create_client
from langchain_groq import ChatGroq

load_dotenv()

# Init clients (all free)
embedder = SentenceTransformer('all-MiniLM-L6-v2')
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_ANON_KEY"))
llm = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model="llama-3.1-8b-instant")

# ---- INGEST: Load PDF and store in Supabase ----
def ingest_pdf(pdf_path):
    print(f"Loading {pdf_path}...")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # Split into small chunks (better search accuracy)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    print(f"Storing {len(chunks)} chunks in Supabase...")
    for i, chunk in enumerate(chunks):
        embedding = embedder.encode(chunk.page_content).tolist()
        supabase.table("documents").insert({
            "content": chunk.page_content,
            "metadata": {"source": pdf_path, "page": chunk.metadata.get("page", 0)},
            "embedding": embedding
        }).execute()
        print(f"  Stored chunk {i+1}/{len(chunks)}")
    print("Done ingesting!")

# ---- QUERY: Ask a question ----
def ask(question):
    q_embedding = embedder.encode(question).tolist()
    results = supabase.rpc("match_documents", {
        "query_embedding": q_embedding,
        "match_count": 3,
        "match_threshold": 0.2
    }).execute()

    if not results.data:
        return "No relevant content found in the documents."

    context = "\n\n".join([r["content"] for r in results.data])
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say 'I don't know'.

Context:
{context}

Question: {question}
Answer:"""
    return llm.invoke(prompt).content

# ---- MAIN ----
if __name__ == "__main__":
    # First time: ingest a PDF
    # ingest_pdf("Question_bank.pdf")  # uncomment this line to ingest

    # Then ask questions
    while True:
        q = input("\nAsk a question (or 'exit'): ")
        if q == "exit":
            break
        print("\nAnswer:", ask(q))