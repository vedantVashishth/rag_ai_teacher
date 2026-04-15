import json
import numpy as np
import ollama

MAX_CHARS = 1000

def split_text(text, max_chars=MAX_CHARS):
    parts = []
    start = 0
    while start < len(text):
        end = start + max_chars
        parts.append(text[start:end])
        start = end
    return parts


def embed_chunks(chunks_json_path: str):
    with open(chunks_json_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    embeddings = []
    expanded_chunks = []

    for chunk in chunks:
        text = chunk["text"]

        if len(text) <= MAX_CHARS:
            response = ollama.embeddings(
                model="nomic-embed-text",
                prompt=text
            )
            embeddings.append(response["embedding"])
            expanded_chunks.append(chunk)
        else:
            parts = split_text(text)
            for part in parts:
                response = ollama.embeddings(
                    model="nomic-embed-text",
                    prompt=part
                )
                embeddings.append(response["embedding"])
                expanded_chunks.append({
                    "start": chunk["start"],
                    "end": chunk["end"],
                    "text": part
                })

    embeddings = np.array(embeddings, dtype="float32")
    
    embeddings_path = chunks_json_path.replace("_chunks.json", "_embeddings.npy")
    np.save(embeddings_path, embeddings)
    return embeddings, expanded_chunks


if __name__ == "__main__":
    path = input("Enter path to chunks json: ").strip()
    embeddings, chunks = embed_chunks(path)
    print("Embeddings shape:", embeddings.shape)
