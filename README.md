# 🏦 Pakistani Banking RAG Chatbot
## Final Year Project — BS Mathematics

---

## 📋 PROJECT TITLE SUGGESTIONS

1. **"Design and Implementation of a Retrieval-Augmented Generation System for Pakistani Banking Query Resolution"**
2. **"An Intelligent Banking Information System Using Vector Embeddings and Large Language Models"**
3. **"Mathematical Foundations of Neural Information Retrieval: A RAG-Based Banking Assistant for Pakistan"**

---

## 📁 Project Structure

```
rag-app/
├── app.py              ← Main application (RAG pipeline + Gradio UI)
├── data.txt            ← Pakistani banking knowledge base
├── pdf_loader.py       ← Extension: load PDFs & Word docs
├── requirements.txt    ← Python dependencies
└── README.md           ← This file
```

---

## 🧮 MATHEMATICAL FOUNDATIONS (For FYP)

### 1. Vector Embeddings

A **text embedding** maps a string of text into a high-dimensional vector space:

```
E: text → ℝ^d
```

Where `d` is the embedding dimension (384 for MiniLM, 768 for BERT).

Texts with similar **semantic meaning** are mapped to vectors that are **close** in the embedding space. This is the core mathematical insight behind RAG.

**Example:**
```
E("home loan Pakistan") ≈ E("housing finance requirements")
```
Both produce similar vectors even though the words differ.

---

### 2. Cosine Similarity

Given two vectors **u**, **v** ∈ ℝ^d:

```
cos(u, v) = (u · v) / (||u|| × ||v||)
```

Where:
- `u · v = Σ(u_i × v_i)` is the dot product
- `||u|| = √(Σ u_i²)` is the L2 norm (Euclidean length)

**Properties:**
- Range: [-1, 1]
- cos = 1: identical direction (same meaning)
- cos = 0: perpendicular (unrelated)
- cos = -1: opposite meaning

**After L2-normalization** (||u|| = ||v|| = 1):
```
cos(u, v) = u · v
```
This is why FAISS `IndexFlatIP` (Inner Product) equals cosine similarity when embeddings are normalized.

---

### 3. Linear Algebra of Embeddings

The embedding matrix **W** ∈ ℝ^(d × V) maps token indices to vectors:

```
embedding(token_i) = W[:, i]
```

Modern transformers (BERT, MiniLM) produce **contextual embeddings** — the same word gets different vectors in different contexts, captured via the attention mechanism:

```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

Where Q (queries), K (keys), V (values) are linear projections of the input.

---

### 4. FAISS: Maximum Inner Product Search (MIPS)

Given query vector **q** and document matrix **D** ∈ ℝ^(n × d):

```
MIPS(q, D) = argmax_{i=1..n} { q^T × D[i] }
```

**IndexFlatIP** solves this exactly in O(n×d) time.

For large-scale applications, **IndexIVFFlat** uses k-means clustering:
1. Cluster documents into k clusters
2. Assign query to nearest cluster(s)
3. Search only within those clusters

Reduces time complexity from O(n×d) to O(k + n/k × d)

---

### 5. Optimization in Neural Retrievers

Sentence transformers are trained using **Contrastive Learning**:

**Loss function (Multiple Negatives Ranking Loss):**
```
L = -log [ exp(sim(q, d+)) / Σ_j exp(sim(q, d_j)) ]
```

Where:
- `d+` = positive (relevant) document
- `d_j` = all documents in batch (most are negatives)

This pushes query vectors **closer** to relevant documents and **farther** from irrelevant ones in the embedding space.

---

## 🚀 DEPLOYMENT ON HUGGING FACE SPACES

### Step 1: Create a Hugging Face Account
1. Go to [huggingface.co](https://huggingface.co)
2. Sign up for a free account
3. Verify your email

### Step 2: Create a New Space
1. Click your profile → **New Space**
2. **Space name**: `pakistan-banking-chatbot`
3. **License**: MIT
4. **SDK**: Select **Gradio**
5. **Hardware**: CPU Basic (Free)
6. Click **Create Space**

### Step 3: Upload Your Files

**Method A: Web Interface (Recommended for Chromebook)**
1. Go to your Space → Click **Files** tab
2. Click **Add file** → **Upload files**
3. Upload: `app.py`, `data.txt`, `requirements.txt`, `pdf_loader.py`
4. Click **Commit changes**

**Method B: Git (If you have Git installed)**
```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/pakistan-banking-chatbot
cd pakistan-banking-chatbot
cp /path/to/your/files/* .
git add .
git commit -m "Initial deployment"
git push
```

### Step 4: Monitor Deployment
1. Go to the **App** tab in your Space
2. Click **Logs** to see build progress
3. First build takes 5-10 minutes (installing packages)
4. The app will show **Running** when ready

### Step 5: Share Your App
Your app will be live at:
```
https://huggingface.co/spaces/YOUR_USERNAME/pakistan-banking-chatbot
```

---

## 💻 RUNNING ON CHROMEBOOK (Local Development)

Since Chromebook runs ChromeOS, use **Linux (Crostini)** environment:

### Enable Linux on Chromebook:
1. Settings → **Advanced** → **Developers**
2. Enable **Linux development environment**
3. Click **Set up** and wait for installation

### Install Python:
```bash
sudo apt update
sudo apt install python3 python3-pip -y
```

### Install Dependencies:
```bash
cd rag-app
pip3 install -r requirements.txt
```

### Run the App:
```bash
python3 app.py
```

Open your browser at: `http://localhost:7860`

---

## 🔧 EXTENDING WITH REAL BANK DATA

### Loading PDFs from HBL/UBL/Meezan:

```python
from pdf_loader import load_directory, chunk_with_metadata

# Download PDF brochures from bank websites and place in this folder
docs = load_directory("./bank_pdfs/")
chunk_dicts = chunk_with_metadata(docs)
chunks = [c["text"] for c in chunk_dicts]
```

### Recommended PDF Sources:
- **HBL**: hbl.com → Products & Services PDFs
- **Meezan Bank**: meezanbank.com → Islamic Banking guides
- **SBP**: sbp.org.pk → Consumer Protection frameworks
- **UBL**: ubldigital.com → Product brochures

---

## 💬 ADVANCED FEATURES

### 1. Chat Memory
The current `respond()` function in `app.py` already receives `history` from Gradio's `ChatInterface`. This history is passed to `build_prompt()` which includes the last 3 conversation turns automatically.

### 2. Multi-Language Support (Urdu)
```python
# Add to data.txt or create urdu_data.txt with Urdu banking info
# The MiniLM model supports multilingual text
# For better Urdu support, use:
# model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
```

### 3. Better Generator Models
For higher quality answers (requires more RAM/GPU):
```python
# Better models to try on HF Spaces GPU:
generator = load_generator("google/flan-t5-large")     # 780MB
generator = load_generator("google/flan-t5-xl")        # 3GB - needs GPU
# For instruction-following:
generator = load_generator("mistralai/Mistral-7B-Instruct-v0.2")  # needs GPU
```

---

## 🎓 VIVA QUESTIONS & ANSWERS

### Q1: What is RAG and why is it better than a pure LLM?
**A:** RAG (Retrieval-Augmented Generation) combines a retriever that finds relevant documents from a knowledge base with a generator (LLM) that produces answers. It is better than pure LLMs because: (1) it reduces hallucination by grounding answers in retrieved facts, (2) the knowledge base can be updated without retraining the model, and (3) it is more cost-effective than fine-tuning large models.

### Q2: Explain the mathematical role of cosine similarity in your system.
**A:** Cosine similarity measures the angle between two vectors in high-dimensional space: cos(u,v) = (u·v)/(||u||·||v||). In our system, both the query and document chunks are embedded into ℝ^384. A high cosine similarity (close to 1) means the vectors point in the same direction, indicating semantic similarity. FAISS uses this to efficiently find the top-k most relevant chunks for any given query.

### Q3: What is the curse of dimensionality and how does FAISS address it?
**A:** In high-dimensional spaces, all points tend to become equidistant, making nearest-neighbor search unreliable. FAISS addresses this through: (1) exact brute-force search for smaller datasets (IndexFlatIP), (2) IVF (Inverted File Index) which clusters vectors using k-means and searches only nearby clusters, and (3) HNSW (Hierarchical Navigable Small World) graphs for approximate nearest-neighbor search at scale.

### Q4: How do transformer-based embeddings differ from TF-IDF vectors?
**A:** TF-IDF creates sparse vectors based on word frequency — it cannot capture semantic meaning (synonyms get different representations). Transformer embeddings are dense vectors in ℝ^d (e.g., 384 dimensions) where meaning is captured through the attention mechanism trained on billions of text pairs. Semantically similar sentences cluster together in the embedding space regardless of the specific words used.

### Q5: What mathematical optimization is used to train the embedding model?
**A:** The SentenceTransformer (MiniLM) uses contrastive learning with Multiple Negatives Ranking Loss: L = -log[exp(sim(q,d+)) / Σ_j exp(sim(q,d_j))]. This is essentially a softmax cross-entropy loss where the positive pair (query, relevant doc) should have higher similarity than all negative pairs in the batch. Gradient descent minimizes this loss, pulling similar text embeddings closer and pushing dissimilar ones apart in the vector space.

---

## 📈 FURTHER IMPROVEMENTS

1. **Re-ranking**: Add a cross-encoder re-ranker after initial FAISS retrieval for better precision
2. **Hybrid Search**: Combine dense (FAISS) and sparse (BM25) retrieval for better recall
3. **Fine-tuned Embeddings**: Fine-tune MiniLM on Pakistani banking text pairs
4. **API Integration**: Integrate real-time SBP policy rates and bank product APIs
5. **Evaluation Framework**: Implement RAGAS metrics (faithfulness, answer relevancy, context recall)
6. **Caching**: Cache embeddings to disk so the app loads faster on restart
7. **Query Expansion**: Use the LLM to rewrite/expand the query before retrieval

---

*🎓 BS Mathematics FYP | Pakistani Banking RAG System*
