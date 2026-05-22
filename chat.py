import chromadb
import ollama
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_or_create_collection(name="rag_documents")


def retrieve_context(question, n_results=3):
    question_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results
    )

    documents = results["documents"][0]
    return "\n\n".join(documents)


def ask_chatbot(question):
    context = retrieve_context(question)

    prompt = f"""
You are a helpful RAG chatbot.
Answer the user's question using only the context below.
If the answer is not in the context, say: "I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""

    response = ollama.generate(
        model="llama3.2",
        prompt=prompt
    )

    return response["response"]


if __name__ == "__main__":
    while True:
        question = input("\nAsk a question: ")

        if question.lower() in ["exit", "quit"]:
            break

        answer = ask_chatbot(question)
        print("\nAnswer:", answer)