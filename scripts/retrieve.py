import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve_top_k(question_embedding, chunk_embeddings, chunks, k=5):
    scores = []

    for emb, chunk in zip(chunk_embeddings, chunks):
        score = cosine_similarity(question_embedding, emb)
        scores.append((score, chunk))

    scores.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scores[:k]]
