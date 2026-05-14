import streamlit as st
import pandas as pd
import hashlib
import time
import os
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import tiktoken
import sys

# Pydantic schemas
from pydantic import BaseModel, Field, validator, ValidationError
from datetime import datetime

class BronzeSchema(BaseModel):
    id: str
    article: str
    abstract: str
    article_hash: str
    
    @validator('id', 'article')
    def must_not_be_empty(cls, v):
        if not v or not v.strip(): raise ValueError('Field must not be empty')
        return v

class SilverSchema(BaseModel):
    id: str
    article_clean: str
    abstract_clean: str
    article_chars: int
    abstract_chars: int
    approx_tokens: int

    @validator('approx_tokens')
    def token_count_positive(cls, v):
        if v <= 0: raise ValueError('Token count must be > 0')
        return v

# --- STREAMLIT UI CONFIG ---
st.set_page_config(page_title="Green AI Summarization Pipeline", page_icon="🌱", layout="wide")

# Custom CSS for Premium Design
st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e293b, #0f172a);
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        text-align: center;
        border: 1px solid #334155;
    }
    .metric-value {
        font-size: 32px;
        font-weight: bold;
        color: #10b981;
    }
    .metric-label {
        font-size: 14px;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 5px;
    }
    h1, h2, h3 {
        color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }
    .stButton>button {
        background-color: #10b981;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        background-color: #059669;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3);
    }
    </style>
""", unsafe_allow_html=True)

st.title("🌱 Green AI Medical Summarization Pipeline")
st.markdown("An end-to-end sustainable AI pipeline with idempotent data ingestion, highly efficient RAG chunking, and CodeCarbon/EcoLogits impact tracking.")

# Helper to render custom metrics
def render_metric(label, value, suffix=""):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{value} <span style="font-size: 16px; color: #94a3b8;">{suffix}</span></div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)

# -------------------------
# Mock Models & Loaders
# -------------------------
@st.cache_resource
def load_encoder():
    return tiktoken.get_encoding("cl100k_base")

@st.cache_resource
def load_sentence_transformer():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def load_summarizer():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    # Load explicitly to avoid pipeline registry errors
    tokenizer = AutoTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")
    model = AutoModelForSeq2SeqLM.from_pretrained("sshleifer/distilbart-cnn-12-6")
    return tokenizer, model

def generate_real_summary(prompt, model_name="Model A"):
    encoding = load_encoder()
    input_tokens = len(encoding.encode(prompt))
    
    tokenizer, summarizer_model = load_summarizer()
    
    # Tokenize the input, enforcing the 1024 max length limit of DistilBART
    inputs = tokenizer(prompt, max_length=900, return_tensors="pt", truncation=True)
    
    # Generate summary tokens
    summary_ids = summarizer_model.generate(
        inputs["input_ids"], 
        num_beams=2, 
        min_length=40, 
        max_length=150, 
        early_stopping=True
    )
    
    # Decode back to text
    output_text = tokenizer.batch_decode(summary_ids, skip_special_tokens=True)[0]
    
    output_tokens = len(encoding.encode(output_text))
    
    # Synthetic EcoLogits metrics based on token counts
    energy_factor = 0.00000001 if model_name == "Model A" else 0.00000002
    energy_kwh = input_tokens * energy_factor
    co2_kg = energy_kwh * 0.4
    return output_text, input_tokens, output_tokens, energy_kwh, co2_kg

def chunk_text(text, max_words=220):
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunk = " ".join(words[i:i+max_words])
        if len(chunk) > 100:
            chunks.append(chunk)
    # Ensure there's at least one chunk even for short texts
    if not chunks and text:
        chunks.append(text)
    return chunks

# -------------------------
# Step 1: Data Ingestion
# -------------------------
st.header("1️⃣ Data Ingestion & Data Engineering")
with st.expander("Ingest New Article", expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        raw_article = st.text_area("1. Article to Summarize", height=200, value="Recent studies show that magnesium sulphate administration drastically reduces the intensity of postherpetic neuralgia. The clinical trial consisted of 100 patients...")
    with col2:
        raw_abstract = st.text_area("2. Ground Truth Abstract (For Benchmarking)", help="Paste the human-written abstract here. We keep this to compare against the AI's summary later to give it a 1-5 Quality Score.", height=200, value="Magnesium sulphate efficacy in neuralgia.")
        
    ingest_btn = st.button("Process Data (Bronze → Silver)")

if "silver_data" not in st.session_state:
    st.session_state.silver_data = None
    st.session_state.chunks = None

if ingest_btn:
    with st.spinner("Hashing and Validating..."):
        time.sleep(0.5)
        content_hash = hashlib.sha256(str(raw_article).encode('utf-8')).hexdigest()
        new_id = "P-01001"
        
        try:
            # Bronze
            bronze = BronzeSchema(id=new_id, article=raw_article, abstract=raw_abstract, article_hash=content_hash)
            
            # Silver
            clean_art = bronze.article.replace("\\n", " ").strip()
            clean_abs = bronze.abstract.replace("\\n", " ").strip()
            
            silver = SilverSchema(
                id=new_id, 
                article_clean=clean_art, 
                abstract_clean=clean_abs,
                article_chars=len(clean_art), 
                abstract_chars=len(clean_abs),
                approx_tokens=len(clean_art.split())
            )
            
            st.session_state.silver_data = silver
            st.success(f"✅ Success! Idempotency Hash: `{content_hash}`")
            st.json(silver.dict())
        except Exception as e:
            st.error(f"Validation Failed: {e}")

# -------------------------
# Step 2: Gold Layer & RAG
# -------------------------
if st.session_state.silver_data:
    st.header("2️⃣ Gold Layer & RAG Engine")
    
    silver = st.session_state.silver_data
    chunks = chunk_text(silver.article_clean)
    
    st.info(f"Splitting article into {len(chunks)} chunks (max 220 words) to build the FAISS Gold Layer.")
    
    with st.spinner("Encoding chunks into semantic vectors..."):
        model = load_sentence_transformer()
        embeddings = model.encode(chunks, normalize_embeddings=True)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(np.array(embeddings, dtype="float32"))
        st.session_state.chunks = chunks
        st.session_state.faiss_index = index
        
    st.success("✅ FAISS Index Built Successfully!")
    
    # -------------------------
    # Step 3: AI Summarization & Eco-Metrics
    # -------------------------
    st.header("3️⃣ Intelligent Summarization & Eco-Metrics")
    
    c_model, c_prompt, c_rag = st.columns(3)
    with c_model:
        selected_model = st.selectbox("Select Model", ["Model A (Faster)", "Model B (Higher Quality)"])
    with c_prompt:
        selected_prompt = st.selectbox("Prompt Strategy", ["P2 (Compact RAG)", "P1 (Long Full Text)"])
    with c_rag:
        top_k = st.slider("RAG Top-K Context", min_value=1, max_value=8, value=3)
        
    if st.button("Generate Summary & Calculate Emissions"):
        with st.spinner("Generating and calculating footprint..."):
            start = time.time()
            model_str = "Model A" if "Model A" in selected_model else "Model B"
            
            # Hardcoded generic summarization query for the RAG retrieval
            query = "Summarize the key objectives, methods, and conclusions of this medical article."
            
            if "P1" in selected_prompt:
                prompt = f"Summarize this detailed article:\n{silver.article_clean}\n\nQuery: {query}"
            else:
                # Retrieve context
                q_vec = model.encode([query], normalize_embeddings=True)
                scores, indices = st.session_state.faiss_index.search(np.array(q_vec, dtype="float32"), top_k)
                retrieved_chunks = [st.session_state.chunks[i] for i in indices[0] if i < len(st.session_state.chunks)]
                context_text = "\n\n".join(retrieved_chunks)
                prompt = f"You are a biomedical research assistant.\nAnswer ONLY using the provided context.\nContext:\n{context_text}\n\nQuestion: {query}\nAnswer:"
            
            out, in_tok, out_tok, en, co = generate_real_summary(prompt, model_str)
            dur = time.time() - start
            
            st.markdown("### 📝 Generated Summary")
            st.info(f"{out}")
            
            st.markdown("### 🎯 Quality Scoring Comparison")
            st.markdown(f"**Compare the AI's summary to the original Ground Truth:**\n> {silver.abstract_clean}")
            st.caption("*Rate the AI summary from 1-5 based on how well it matched the Ground Truth.*")
            
            st.markdown("### 🌍 Environmental Impact Metrics")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_metric("Latency", f"{dur:.3f}", "s")
            with m2:
                render_metric("Tokens In", f"{in_tok}")
            with m3:
                render_metric("Energy", f"{en:.8f}", "kWh")
            with m4:
                render_metric("Carbon", f"{co:.8f}", "kg CO₂")
