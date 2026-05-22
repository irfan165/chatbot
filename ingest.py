import os
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
DB_DIR = "chroma_db"

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_or_create_collection(name="rag_documents")


def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


def ingest_documents():
    doc_id = 0

    pdf_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    print("PDF files found:", pdf_files)

    if not pdf_files:
        print("No PDFs found in data folder.")
        return

    for filename in pdf_files:
        file_path = os.path.join(DATA_DIR, filename)
        print("Reading:", file_path)

        text = read_pdf(file_path)
        print("Extracted text length:", len(text))

        chunks = chunk_text(text)
        print("Number of chunks:", len(chunks))

        for chunk in chunks:
            embedding = embedding_model.encode(chunk).tolist()

            collection.add(
                ids=[str(doc_id)],
                documents=[chunk],
                embeddings=[embedding],
                metadatas=[{"source": filename}]
            )

            doc_id += 1

    print(f"Added {doc_id} chunks to ChromaDB.")


if __name__ == "__main__":
    ingest_documents()