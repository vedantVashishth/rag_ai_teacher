import os
import json
import ollama
import numpy as np
from extract_chunks import extract_chunks
from embed_chunks import embed_chunks
from retrieve import retrieve_top_k

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

url = input("Enter YouTube video URL: ").strip()

chunks = extract_chunks(url)

video_id = None
for file in os.listdir(OUTPUT_DIR):
    if file.endswith("_chunks.json"):
        video_id = file.replace("_chunks.json", "")
        break

chunks_path = os.path.join(OUTPUT_DIR, f"{video_id}_chunks.json")
embeddings_path = os.path.join(OUTPUT_DIR, f"{video_id}_embeddings.npy")

if os.path.exists(embeddings_path):
    embeddings = np.load(embeddings_path)
else:
    embeddings, chunks = embed_chunks(chunks_path)

print(f"Video ready | Chunks: {len(chunks)}")

while True:
    question = input("\nAsk a question (or type exit): ").strip()
    if question.lower() == "exit":
        break

    q_emb = ollama.embeddings(
        model="nomic-embed-text",
        prompt=question
    )["embedding"]

    top_chunks = retrieve_top_k(q_emb, embeddings, chunks, k=5)

    context = "\n\n".join(c["text"] for c in top_chunks)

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
