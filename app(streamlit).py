import os
import json
import numpy as np
import streamlit as st
import ollama

from scripts.extract_chunks import extract_chunks
from scripts.embed_chunks import embed_chunks
from scripts.retrieve import retrieve_top_k

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

st.set_page_config(page_title="Ask YouTube Video", layout="centered")
st.title("Ask Questions from a YouTube Video")

# Session state
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None

# Input: YouTube URL
video_url = st.text_input("Enter YouTube video URL")

# Process video button
if st.button("Process Video"):
    if not video_url.strip():
        st.warning("Please enter a YouTube URL")
    else:
        with st.spinner("Processing video..."):
            chunks = extract_chunks(video_url)

            # Find latest chunks file (folder scan, as requested)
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
            else:
                embeddings, chunks = embed_chunks(chunks_path)
                np.save(embeddings_path, embeddings)

            st.session_state.chunks = chunks
            st.session_state.embeddings = embeddings

        st.success(f"Video processed. Total chunks: {len(chunks)}")

# Ask question section
if st.session_state.chunks is not None:
    question = st.text_input("Ask a question about the video")

    if st.button("Get Answer"):
        if not question.strip():
            st.warning("Please enter a question")
        else:
            with st.spinner("Thinking..."):
                q_emb = ollama.embeddings(
                    model="nomic-embed-text",
                    prompt=question
                )["embedding"]

                top_chunks = retrieve_top_k(
                    q_emb,
                    st.session_state.embeddings,
                    st.session_state.chunks,
                    k=5
                )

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
                    model="masteral",
                    messages=[{"role": "user", "content": prompt}]
                )

            st.subheader("Answer")
            st.write(response["message"]["content"])
