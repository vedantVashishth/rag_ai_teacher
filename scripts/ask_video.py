import json
import numpy as np
import ollama
from embed_chunks import embed_chunks
from retrieve import retrieve_top_k

chunks_path = input("Enter path to chunks json: ").strip()

chunk_embeddings, chunks = embed_chunks(chunks_path)

while True:
    question = input("\nAsk a question (or type exit): ").strip()
    if question.lower() == "exit":
        break

    q_emb = ollama.embeddings(
        model="nomic-embed-text",
        prompt=question
    )["embedding"]

    relevant_chunks = retrieve_top_k(
        q_emb,
        chunk_embeddings,
        chunks,
        k=5
    )

    context = "\n\n".join(c["text"] for c in relevant_chunks)

    prompt = f"""
Answer the question using only the context below.
If the answer is not present, say "Not mentioned in the video".

Context:
{context}

Question:
{question}
"""

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\nAnswer:")
    print(response["message"]["content"])
