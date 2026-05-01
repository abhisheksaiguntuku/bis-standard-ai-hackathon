import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

def ingest_pdf(pdf_path: str, index_path: str):
    print(f"Loading PDF from {pdf_path}...")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    print(f"Loaded {len(documents)} pages. Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    docs = text_splitter.split_documents(documents)
    
    print(f"Created {len(docs)} chunks. Generating embeddings...")
    # Use a fast local model for embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(docs, embeddings)
    
    print(f"Saving index to {index_path}...")
    vectorstore.save_local(index_path)
    print("Ingestion complete!")

if __name__ == "__main__":
    pdf_file = "data/dataset.pdf"
    index_dir = "data/faiss_index"
    ingest_pdf(pdf_file, index_dir)
