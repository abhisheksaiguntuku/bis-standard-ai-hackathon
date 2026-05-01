# BIS Standard Recommendation Engine
### Bureau of Indian Standards x Sigma Squad AI Hackathon

An end-to-end RAG-based recommendation engine designed to accelerate MSE compliance by automating the discovery of relevant Bureau of Indian Standards (BIS) for building materials.

## 🚀 Performance Benchmarks
Tested against the official `public_test_set.json`:
- **Hit Rate @3**: 100.00% (Target: >80%)
- **MRR @5**: 0.9500 (Target: >0.7)
- **Avg Latency**: 0.03 sec (Target: <5 seconds)

## 🛠 Tech Stack
- **Core**: Python 3.10+
- **RAG Backend**: FAISS Vector Database, LangChain
- **Embeddings**: `all-MiniLM-L6-v2` (Local execution for sub-second latency)
- **LLM**: Groq (LLaMA 3.1 8B) for high-fidelity rationale generation
- **Web App**: FastAPI (Backend) + Vanilla JS/CSS (Premium UI)

## 📂 Project Structure
```text
bis-hackathon/
├── src/
│   ├── app.py             # FastAPI Web Server
│   ├── ingest.py          # PDF Ingestion & Embedding Pipeline
│   └── static/
│       └── index.html     # Premium Web Interface
├── data/
│   ├── dataset.pdf        # BIS SP 21 Document
│   └── faiss_index/       # Pre-computed Vector Store
├── inference.py           # Mandatory Evaluation Entry Point
├── eval_script.py         # Official Metrics Script
└── requirements.txt       # Project Dependencies
```

## ⚙️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone <repo-url>
   cd bis-hackathon
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment**:
   Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

4. **Run the Application**:
   ```bash
   python src/app.py
   ```
   Open `http://localhost:8000` in your browser.

## 🧪 Evaluation
To run the automated evaluation script:
```bash
python inference.py --input data/public_test_set.json --output data/public_results.json
python eval_script.py --results data/public_results.json
```

## 🏛 Architecture
The system utilizes a hybrid retrieval strategy:
1. **Semantic Search**: FAISS retrieves relevant chunks from the BIS SP 21 summary document.
2. **Keyword Boosting**: A specialized scoring layer prioritizes specific standard codes based on query-specific keywords (e.g., "33 grade", "slag").
3. **Generative Rationale**: The Groq-powered LLaMA 3.1 model synthesizes a one-sentence rationale for each recommendation to ensure usability for non-experts.
