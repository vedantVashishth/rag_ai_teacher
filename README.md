# 🎓 RAG AI Teacher

An AI-powered **Retrieval-Augmented Generation (RAG)** application that allows users to ask questions about any YouTube video. The application extracts the video's transcript, converts it into semantic embeddings, retrieves the most relevant context for a query, and generates accurate answers using a local Large Language Model (LLM) running through **Ollama**.

---

## ✨ Features

- 🎥 Process any YouTube video using its URL
- 📝 Extract transcript and split it into meaningful chunks
- 🧠 Generate vector embeddings using `nomic-embed-text`
- 🔍 Retrieve the most relevant transcript chunks using semantic search
- 🤖 Generate context-aware answers using the Mistral LLM
- 🌐 Available with both:
  - Flask REST API
  - Streamlit Web Interface
- 💾 Automatically stores embeddings for faster future queries

---

# 🏗️ Architecture

```text
                YouTube URL
                     │
                     ▼
          Transcript Extraction
                     │
                     ▼
             Text Chunking
                     │
                     ▼
       Embedding Generation
      (nomic-embed-text)
                     │
                     ▼
        Store Embeddings (.npy)
                     │
                     ▼
        User asks a Question
                     │
                     ▼
      Generate Question Embedding
                     │
                     ▼
      Semantic Similarity Search
                     │
                     ▼
      Retrieve Top-K Chunks
                     │
                     ▼
      Build Context Prompt
                     │
                     ▼
      Mistral (via Ollama)
                     │
                     ▼
             Final Answer
```

---

# 📂 Project Structure

```
rag_ai_teacher/
│
├── app(streamlit).py        # Streamlit frontend
├── app(Flask).py            # Flask REST API
├── scripts/
│   ├── extract_chunks.py
│   ├── embed_chunks.py
│   └── retrieve.py
│
├── output/
│   ├── *_chunks.json
│   └── *_embeddings.npy
│
├── templates/
│   └── index.html
│
├── requirements.txt
└── README.md
```

---

# ⚙️ Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Backend |
| Flask | REST API |
| Streamlit | Web UI |
| Ollama | Local LLM inference |
| Mistral | Question answering model |
| nomic-embed-text | Embedding model |
| NumPy | Vector storage |
| JSON | Chunk storage |

---

# 🔄 Workflow

1. User enters a YouTube URL.
2. Transcript is extracted.
3. Transcript is divided into smaller chunks.
4. Each chunk is converted into embeddings.
5. Embeddings are saved locally.
6. User asks a question.
7. The question is embedded.
8. Top-K similar chunks are retrieved.
9. Retrieved chunks become the context.
10. Mistral generates the final answer.

---

# 📦 Installation

Clone the repository

```bash
git clone https://github.com/VedantVashishth/rag_ai_teacher.git

cd rag_ai_teacher
```

Create virtual environment

```bash
python -m venv .venv
```

Activate

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🦙 Install Ollama

Download Ollama

https://ollama.com/

Pull required models

```bash
ollama pull mistral
ollama pull nomic-embed-text
```

Verify

```bash
ollama list
```

---

# 🚀 Running the Streamlit App

```bash
streamlit run "app(streamlit).py"
```

Open

```
http://localhost:8501
```

---

# 🚀 Running the Flask API

```bash
python "app(Flask).py"
```

API runs on

```
http://127.0.0.1:5000
```

---

# 📡 API Endpoints

## Process a Video

**POST**

```
/process
```

Request

```json
{
  "video_url": "https://www.youtube.com/watch?v=VIDEO_ID"
}
```

Response

```json
{
  "message": "Video processed",
  "num_chunks": 125
}
```

---

## Ask a Question

**POST**

```
/ask
```

Request

```json
{
  "question": "What is Retrieval Augmented Generation?"
}
```

Response

```json
{
  "answer": "..."
}
```

---

# 🧠 Models Used

### Embedding Model

```
nomic-embed-text
```

Used to generate semantic vector embeddings.

### LLM

```
mistral
```

Used for final answer generation.

---

# 📸 Demo

Example interaction

```
YouTube URL:
https://youtu.be/xxxxxxxx

Question:
What is RAG?

Answer:
Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with language models...
```

---

# 🔍 Retrieval Strategy

The application performs semantic retrieval by:

- Embedding the user's question
- Computing similarity against stored embeddings
- Selecting Top-K relevant transcript chunks
- Building a context prompt
- Sending the prompt to the LLM

This ensures answers are grounded in the video's transcript.

---

# 💡 Future Improvements

- FAISS vector database
- ChromaDB support
- Multiple video indexing
- PDF document support
- Conversation memory
- Source citations
- Hybrid search (BM25 + Vector Search)
- Docker deployment
- Hugging Face model support

---

# 🤝 Contributing

Contributions are welcome.

1. Fork the repository
2. Create a new branch

```bash
git checkout -b feature-name
```

3. Commit changes

```bash
git commit -m "Added new feature"
```

4. Push

```bash
git push origin feature-name
```

5. Open a Pull Request

---

# 📄 License

This project is licensed under the MIT License.

---

# 👨‍💻 Author

**Vedant Vashishth**

GitHub:
https://github.com/VedantVashishth

---

## ⭐ If you found this project useful, please give it a star!
