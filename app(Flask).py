import os
import json
import numpy as np
from flask import Flask, request, jsonify, render_template
import ollama

from scripts.extract_chunks import extract_chunks
from scripts.embed_chunks import embed_chunks
from scripts.retrieve import retrieve_top_k

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

STATE = {
    "chunks": None,
    "embeddings": None
}

# 🔥 FRONTEND ROUTE
@app.route("/")
def home():
    return render_template("index.html")


# 🔹 PROCESS VIDEO
@app.route("/process", methods=["POST"])
def process_video():
    data = request.json
    video_url = data.get("video_url", "").strip()

    if not video_url:
        return jsonify({"error": "video_url is required"}), 400

    chunks = extract_chunks(video_url)

    chunk_files = [
        f for f in os.listdir(OUTPUT_DIR)
        if f.endswith("_chunks.json")
    ]

    chunk_files.sort(
        key=lambda f: os.path.getmtime(os.path.join(OUTPUT_DIR, f)),
        reverse=True
    )

    chunks_path = os.path.join(OUTPUT_DIR, chunk_files[0])
    embeddings_path = chunks_path.replace("_chunks.json", "_embeddings.npy")

    if os.path.exists(embeddings_path):
        embeddings = np.load(embeddings_path)
        with open(chunks_path, "r") as f:
            chunks = json.load(f)
    else:
        embeddings, chunks = embed_chunks(chunks_path)
        np.save(embeddings_path, embeddings)

    STATE["chunks"] = chunks
    STATE["embeddings"] = embeddings

    return jsonify({
        "message": "Video processed",
        "num_chunks": len(chunks)
    })


# 🔹 ASK QUESTION
@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    question = data.get("question", "").strip()

    if STATE["chunks"] is None:
        return jsonify({"error": "Process a video first"}), 400

    q_emb = ollama.embeddings(
        model="nomic-embed-text",
        prompt=question
    )["embedding"]

    top_chunks = retrieve_top_k(
        q_emb,
        STATE["embeddings"],
        STATE["chunks"],
        k=5
    )

    context = "\n\n".join(c["text"] for c in top_chunks)

    prompt = f"""
Answer using ONLY the context.
If not found, say "Not mentioned".

Context:
{context}

Question:
{question}
"""

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )

    return jsonify({
        "answer": response["message"]["content"]
    })


if __name__ == "__main__":
    app.run(debug=True)