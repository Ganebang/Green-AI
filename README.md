# 🌱 Green AI: Sustainable Medical Summarization

Welcome to the **Green AI** pipeline project! This repository contains a production-ready, environmentally conscious data pipeline designed to ingest, process, and summarize complex biomedical articles using Retrieval-Augmented Generation (RAG) while meticulously tracking its computational carbon footprint.

## 🚀 Project Overview

The objective of this project is to process and summarize scientific articles (using the PubMed dataset) while tracking our ecological impact. By adopting a structured data lake approach (Bronze $\rightarrow$ Silver $\rightarrow$ Gold), we ensure the system is scalable, idempotent, and highly transparent.

### ✨ Key Features
1. **Idempotent Data Ingestion:** Safely handles incoming data using SHA-256 hashing to prevent duplicate processing.
2. **Data Contracts (Pydantic):** Strict Bronze/Silver schemas that prevent silent data corruption.
3. **RAG Semantic Engine:** Local `FAISS` vector search combined with HuggingFace embeddings (`all-MiniLM-L6-v2`) to chunk and retrieve relevant context dynamically.
4. **Local Free AI Summarization:** Utilizes a lightweight, fully local HuggingFace model (`distilbart-cnn-12-6`) to generate high-quality summaries without expensive API calls.
5. **Real-time Eco-Metrics:** Features an interactive dashboard that tracks tokens, latency, energy consumption (kWh), and $CO_2$ emissions.

## 📁 Directory Structure

```text
.
├── app/                  # Interactive Streamlit Web Application
│   └── main.py
├── src/                  # Core pipeline logic, Pydantic schemas, and utilities
├── notebooks/            # Jupyter notebooks for prototyping and visualization
├── data/                 # Local data lake (Ignored by Git)
│   ├── bronze/           # Raw, ingested articles
│   ├── silver/           # Cleaned and normalized Parquet files
│   └── gold/             # Semantic chunks and FAISS indices
├── reports/              # Confidential benchmark results (Ignored by Git)
├── requirements.txt      # Python dependencies
└── .gitignore            # Git exclusion rules
```

## 🛠️ Setup Instructions

To get started, initialize your virtual environment and install the required dependencies:

```bash
pip install -r requirements.txt
pip install streamlit torchvision
```

## 💻 Running the Application

This project features a fully interactive Streamlit Web Dashboard. It provides a beautiful visual interface for testing the data ingestion, building the FAISS index, generating AI summaries, and monitoring the environmental tracking metrics.

Run the application locally using the following command in your terminal:
```bash
streamlit run app/main.py
```

## 📓 Exploring the Notebook Pipeline

While the Streamlit app provides a dynamic UI, the core scientific benchmarking and data engineering workflows are preserved in the Jupyter Notebook (`notebooks/Green_AI_Full_Pipeline_Improved.ipynb`). 

You can run this notebook to:
- Programmatically ingest and clean 1000+ articles (Bronze $\rightarrow$ Silver).
- Execute the **Storage Format Benchmark** (CSV vs Parquet) utilizing `CodeCarbon`.
- Construct the complete FAISS Gold layer semantic search engine.
- Generate automated data plots and comparative graphs showcasing token latency and AI $CO_2$ impacts.
