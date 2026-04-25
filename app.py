"""
==============================================================
 Pakistani Banking RAG Chatbot - app.py
 FYP Project | BS Mathematics
 Author: [Your Name]
 Description: Production-level RAG pipeline using FAISS +
              SentenceTransformers + Flan-T5 + Gradio UI
==============================================================
"""

import os
import json
import time
import numpy as np
import faiss
import gradio as gr
from sentence_transformers import SentenceTransformer
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# STEP 1: DOCUMENT INGESTION & CHUNKING
# ─────────────────────────────────────────────

def load_and_chunk_text(filepath: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """
    Load raw text and split into overlapping chunks.

    Mathematical concept:
      Chunking = partitioning the document sequence D into
      subsets C_i of length L with overlap O:
        C_i = D[i*(L-O) : i*(L-O)+L]

    Args:
        filepath: Path to .txt file
        chunk_size: Number of characters per chunk
        overlap: Overlap between consecutive chunks

    Returns:
        List of text chunks
    """
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    # Split on double newlines first (paragraph-aware)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    for para in paragraphs:
        # If paragraph fits in chunk_size, keep whole
        if len(para) <= chunk_size:
            chunks.append(para)
        else:
            # Sliding window chunking with overlap
            start = 0
            while start < len(para):
                end = start + chunk_size
                chunk = para[start:end]
                if chunk.strip():
                    chunks.append(chunk.strip())
                start += chunk_size - overlap

    print(f"✅ Loaded {len(chunks)} chunks from '{filepath}'")
    return chunks


# ─────────────────────────────────────────────
# STEP 2: EMBEDDING GENERATION
# ─────────────────────────────────────────────

def generate_embeddings(chunks: list[str], model_name: str = "all-MiniLM-L6-v2") -> tuple:
    """
    Convert text chunks into dense vector embeddings.

    Mathematical concept:
      Each chunk c_i is mapped to a vector v_i ∈ R^d
      via a neural encoder E: text → R^d
      where d = embedding dimension (384 for MiniLM)

    Cosine Similarity between two embeddings:
      cos(v_i, v_j) = (v_i · v_j) / (||v_i|| * ||v_j||)
      Range: [-1, 1], where 1 = identical meaning

    Args:
        chunks: List of text chunks
        model_name: Sentence transformer model name

    Returns:
        (embedder, embeddings_array)
    """
    print(f"🔄 Loading embedding model: {model_name}")
    embedder = SentenceTransformer(model_name)

    print("🔄 Generating embeddings...")
    embeddings = embedder.encode(
        chunks,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True  # L2 normalize → cosine = dot product
    )

    print(f"✅ Embeddings shape: {embeddings.shape}")  # (n_chunks, 384)
    return embedder, embeddings


# ─────────────────────────────────────────────
# STEP 3: FAISS VECTOR DATABASE
# ─────────────────────────────────────────────

def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Build a FAISS index for fast nearest-neighbor search.

    Mathematical concept:
      FAISS uses Inner Product (IP) search on L2-normalized
      vectors, which is equivalent to Cosine Similarity:
        score(q, d) = q^T * d  (since ||q|| = ||d|| = 1)

    IndexFlatIP = Exact brute-force search
      Time complexity: O(n * d) per query
      n = number of chunks, d = embedding dimension

    For large scale: Use IndexIVFFlat (Inverted File Index)
      Approximates nearest neighbors using clustering (k-means)
      Reduces search to O(k * d) where k << n

    Args:
        embeddings: numpy array of shape (n, d)

    Returns:
        faiss.Index ready for similarity search
    """
    d = embeddings.shape[1]  # embedding dimension

    # Exact inner product index (cosine sim since normalized)
    index = faiss.IndexFlatIP(d)

    # Add all document embeddings to the index
    index.add(embeddings.astype("float32"))

    print(f"✅ FAISS index built: {index.ntotal} vectors, dim={d}")
    return index


# ─────────────────────────────────────────────
# STEP 4: RETRIEVER
# ─────────────────────────────────────────────

def retrieve_top_k(
    query: str,
    embedder: SentenceTransformer,
    index: faiss.Index,
    chunks: list[str],
    k: int = 4
) -> list[str]:
    """
    Retrieve the top-k most relevant chunks for a query.

    Mathematical concept:
      1. Encode query: q = E(query) ∈ R^d
      2. Rank documents by: rank_i = cos(q, d_i) = q^T * d_i
      3. Return top-k chunks where score is highest

      This is a Maximum Inner Product Search (MIPS) problem.

    Args:
        query: User's natural language question
        embedder: Loaded SentenceTransformer model
        index: FAISS index containing document embeddings
        chunks: Original text chunks
        k: Number of top results to retrieve

    Returns:
        List of top-k relevant text chunks
    """
    # Encode and normalize the query
    query_vec = embedder.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    # Search FAISS index
    scores, indices = index.search(query_vec, k)

    # Collect top-k chunks (filter low similarity scores)
    retrieved = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1 and score > 0.1:  # threshold to remove noise
            retrieved.append(chunks[idx])

    return retrieved


# ─────────────────────────────────────────────
# STEP 5: PROMPT ENGINEERING
# ─────────────────────────────────────────────

def build_prompt(query: str, context_chunks: list[str], chat_history: list = None) -> str:
    """
    Construct a structured prompt for the LLM.

    Good prompt structure for RAG:
      [System Role] + [Context] + [Chat History] + [Question]

    This guides the model to use retrieved context
    rather than hallucinating from parametric memory.
    """
    context = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(context_chunks)])

    history_text = ""
    if chat_history:
        recent = chat_history[-3:]  # keep last 3 turns
        for turn in recent:
            history_text += f"User: {turn[0]}\nAssistant: {turn[1]}\n"

    prompt = f"""You are a knowledgeable assistant for Pakistani banking services.
Answer the user's question using ONLY the context provided below.
If the context doesn't contain enough information, say "I don't have enough information about that."
Be concise, accurate, and helpful.

CONTEXT:
{context}

{f"PREVIOUS CONVERSATION:{chr(10)}{history_text}" if history_text else ""}
QUESTION: {query}

ANSWER:"""

    return prompt


# ─────────────────────────────────────────────
# STEP 6: LLM GENERATOR
# ─────────────────────────────────────────────

def load_generator(model_name: str = "google/flan-t5-base"):
    """
    Load the text-generation LLM pipeline.

    Model choices (from lightweight to powerful):
      - google/flan-t5-base      → ~250MB, fast, good quality
      - google/flan-t5-large     → ~780MB, better quality
      - google/flan-t5-xl        → ~3GB, best quality (needs GPU)
      - facebook/opt-350m        → causal LM alternative
      - mistralai/Mistral-7B     → state-of-the-art (needs GPU)

    For Hugging Face Spaces FREE tier: use flan-t5-base or flan-t5-large
    """
    print(f"🔄 Loading LLM: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    generator = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.3,       # lower = more factual
        top_p=0.9,
        repetition_penalty=1.2
    )

    print(f"✅ LLM loaded: {model_name}")
    return generator


# ─────────────────────────────────────────────
# STEP 7: FULL RAG PIPELINE
# ─────────────────────────────────────────────

def rag_pipeline(
    query: str,
    embedder: SentenceTransformer,
    index: faiss.Index,
    chunks: list[str],
    generator,
    chat_history: list = None,
    k: int = 4
) -> tuple[str, list[str]]:
    """
    End-to-end RAG pipeline: Retrieve → Augment → Generate

    Pipeline:
      Query → Encode → FAISS Search → Top-k Chunks
            → Build Prompt → LLM → Answer

    Args:
        query: User question
        embedder: Embedding model
        index: FAISS index
        chunks: All document chunks
        generator: LLM pipeline
        chat_history: Previous conversation turns
        k: Top-k retrieval count

    Returns:
        (answer, retrieved_chunks)
    """
    if not query.strip():
        return "Please enter a question.", []

    # 1. Retrieve relevant context
    retrieved = retrieve_top_k(query, embedder, index, chunks, k=k)

    if not retrieved:
        return "I couldn't find relevant information in the knowledge base.", []

    # 2. Build augmented prompt
    prompt = build_prompt(query, retrieved, chat_history)

    # 3. Generate answer
    try:
        output = generator(prompt, max_new_tokens=256)
        answer = output[0]["generated_text"].strip()

        # Clean up common artifacts
        for prefix in ["ANSWER:", "Answer:", "answer:"]:
            if answer.startswith(prefix):
                answer = answer[len(prefix):].strip()

    except Exception as e:
        answer = f"Error generating response: {str(e)}"

    return answer, retrieved


# ─────────────────────────────────────────────
# STEP 8: GRADIO USER INTERFACE
# ─────────────────────────────────────────────

def create_ui(embedder, index, chunks, generator):
    """
    Build a clean, professional Gradio web interface.
    """

    # Shared chat history state
    chat_history = []

    def respond(message, history):
        """
        Main response function called by Gradio ChatInterface.
        history: list of [user_msg, bot_msg] pairs
        """
        if not message.strip():
            return "Please type a question."

        answer, retrieved_docs = rag_pipeline(
            query=message,
            embedder=embedder,
            index=index,
            chunks=chunks,
            generator=generator,
            chat_history=history,
            k=4
        )

        # Format sources
        sources_text = "\n\n---\n📚 **Sources Used:**\n"
        for i, doc in enumerate(retrieved_docs[:2], 1):
            sources_text += f"\n*[{i}] {doc[:120]}...*"

        return answer + sources_text

    # Example questions
    examples = [
        "How can I open a savings account in Pakistan?",
        "What are the requirements for a home loan in Pakistan?",
        "What is the difference between Islamic banking and conventional banking?",
        "How do I apply for a credit card in HBL?",
        "What is the profit rate on Meezan Bank savings account?",
        "What documents are needed to open a current account?",
        "How does Roshan Digital Account work for overseas Pakistanis?",
        "What are the benefits of National Savings Certificates?",
    ]

    # Custom CSS for professional look
    custom_css = """
    .gradio-container {
        font-family: 'Segoe UI', Arial, sans-serif !important;
        max-width: 900px !important;
        margin: auto !important;
    }
    .chat-message { border-radius: 12px !important; }
    footer { display: none !important; }
    """

    with gr.Blocks(
        title="🏦 Pakistani Banking RAG Chatbot",
        theme=gr.themes.Soft(
            primary_hue="green",
            secondary_hue="blue",
            neutral_hue="slate"
        ),
        css=custom_css
    ) as demo:

        # Header
        gr.Markdown("""
        # 🏦 Pakistani Banking Intelligent Assistant
        ### Powered by RAG (Retrieval-Augmented Generation)
        *Ask anything about banking services in Pakistan — accounts, loans, cards, savings, Islamic banking, and more.*

        ---
        """)

        # Chat interface
        chatbot = gr.ChatInterface(
            fn=respond,
            chatbot=gr.Chatbot(
                height=450,
                show_label=False,
                avatar_images=("👤", "🏦"),
                bubble_full_width=False,
            ),
            textbox=gr.Textbox(
                placeholder="Ask about Pakistani banking services...",
                container=False,
                scale=7,
            ),
            title=None,
            examples=examples,
            cache_examples=False,
            retry_btn="🔄 Retry",
            undo_btn="↩️ Undo",
            clear_btn="🗑️ Clear Chat",
        )

        # Information panel
        with gr.Accordion("📖 About This Application", open=False):
            gr.Markdown("""
            ## Architecture Overview

            This application implements a **RAG (Retrieval-Augmented Generation)** pipeline:

            | Component | Technology Used |
            |-----------|----------------|
            | **Embeddings** | `all-MiniLM-L6-v2` (384-dim vectors) |
            | **Vector DB** | FAISS (IndexFlatIP) |
            | **Retrieval** | Top-k Cosine Similarity Search |
            | **Generator** | Google Flan-T5-Base |
            | **Interface** | Gradio 4.x |

            ## Mathematical Foundation
            - **Embeddings**: Text → R^384 via neural encoder
            - **Similarity**: cos(q,d) = (q·d)/(||q||·||d||)
            - **Retrieval**: argmax_k { cos(query, doc_i) }

            ## Banks Covered
            🟢 HBL • UBL • MCB • Meezan Bank • Allied Bank
            🟢 Bank Alfalah • National Bank • Habib Metro
            🟢 State Bank of Pakistan regulations
            """)

        # Footer
        gr.Markdown("""
        ---
        *🎓 Final Year Project | BS Mathematics | Pakistani Banking RAG System*
        *Built with ❤️ using Hugging Face Transformers, FAISS & Gradio*
        """)

    return demo


# ─────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  🏦 Pakistani Banking RAG Chatbot — Starting Up")
    print("=" * 60)

    # 1. Load and chunk data
    data_path = "data.txt"
    if not os.path.exists(data_path):
        print(f"❌ ERROR: '{data_path}' not found!")
        print("   Please ensure data.txt is in the same directory.")
        return

    chunks = load_and_chunk_text(data_path, chunk_size=300, overlap=50)

    # 2. Generate embeddings
    embedder, embeddings = generate_embeddings(chunks, "all-MiniLM-L6-v2")

    # 3. Build FAISS index
    index = build_faiss_index(embeddings)

    # 4. Load LLM
    generator = load_generator("google/flan-t5-base")

    # 5. Launch Gradio UI
    demo = create_ui(embedder, index, chunks, generator)

    print("\n✅ All components loaded successfully!")
    print("🚀 Launching Gradio interface...\n")

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,           # Set True to get a public link
        show_error=True,
        quiet=False
    )


if __name__ == "__main__":
    main()
