# LangGraph RAG + Weather Agent

**Project overview**

This project implements an agentic pipeline using **LangGraph** with two main functionalities:

1. Fetch **real-time weather** from the OpenWeatherMap API.
2. Answer questions from a **PDF** using Retrieval-Augmented Generation (RAG).

A LangGraph decision node routes queries to either the weather fetcher or the RAG retrieval pipeline. Responses are processed by an LLM (via LangChain), embeddings are generated and stored in **Qdrant**, and the final response is evaluated using **LangSmith**. A simple Streamlit chat UI demonstrates the full workflow. Tests (pytest) cover API handling, LLM processing, and retrieval logic.

---

## Table of contents

* [Repo structure](#repo-structure)
* [Features](#features)
* [Installation](#installation)
* [Environment variables](#environment-variables)
* [Run Qdrant (vector DB)](#run-qdrant-vector-db)
* [Usage — how to run application](#usage--run-application)
* [How it works](#how-it-works)

---

## Repo structure

```
├── app.py                              # Streamlit UI and LangGraph Implementation.
├── data/                               # here, you can add all your PDF's
│   ├──Harrison's 4 Rheumatology.pdf    
|__ system_prompt.py                    # here all the prompts will be there.
|
|__ utils.py                            # helpers
|__ Retrival.py                         # RAG implementation.
|
├── tests/                              # pytest tests
│   ├── test_app.py
│   ├── test_retrieval.py
│   └── test_utils.py
|
├── requirements.txt
├── README.md
├── .env                                # Add your GEMINI_API_KEY and OPEN_WEATHER_API_KEY and LANGSMITH keys..
└── docs/
    └── architecture.md
```

---

## Features

* Decision node uses LLM-assisted classification to route queries to the weather API or RAG pipeline.
* Weather fetching using OpenWeatherMap.
* PDF ingestion: chunking, metadata, embeddings using a chosen sentence-transformers/all-MiniLM-L6-v2 embedding model.
* Embeddings stored in Qdrant vector database.
* RAG query: find top-k relevant chunks and summarize using an LLM.
* Response evaluation and telemetry using LangSmith (LLM evaluation API).
* Streamlit chat UI for demonstration.
* Tests for API, LLM, and retrieval logic.

---

## Prerequisites

* Python 3.9+ (3.10 or 3.11 recommended)
* Docker (recommended) for running Qdrant locally
* Accounts / API keys for the following services:

  * OpenAI or another LLM provider (set `OPENAI_API_KEY` or provider-specific variable)
  * OpenWeatherMap (set `OPENWEATHER_API_KEY`)
  * LangSmith (optional but recommended; set `LANGSMITH_API_KEY`)

---

## Installation

1. Clone the repository

```bash
git clone <your-repo-url>
cd <your-repo-directory>
```

2. Create a virtual environment and activate it

```bash
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
.\.venv\Scripts\activate  # Windows (PowerShell/cmd)
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

Adjust versions as needed.

---

## Environment variables

Create a `.env` file in the repo root (or set environment vars directly).

```
GEMINI_API_KEY = xxxxxxxxx
OPEN_WEATHER_API_KEY = xxxxxxxxxx

export LANGSMITH_TRACING=true
export LANGSMITH_ENDPOINT=https://api.smith.langchain.com
export LANGSMITH_API_KEY=xxxxxxxxxxxxxxxx
export LANGSMITH_PROJECT=<YOUR_PROJECT_NAME>
```

---

## Run Qdrant (vector DB)

Run Qdrant locally with Docker (recommended):

```bash
# Start Qdrant (basic)
docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant:latest
```

---

## Usage — run application

1. Compile all these files using uv package manager.

```bash
uv run PDFHelper.py
uv run Retrival.py
uv run system_prompt.py
uv run utils.py

```
2. Run Streamlit UI

```bash
streamlit run app/streamlit_app.py
```

Open the UI (default `http://localhost:8501`). The chat UI accepts natural language queries. The LangGraph decision node will route requests to either weather or RAG pipeline and show the final response from the LLM.

---

## How it works

**User query** → **LangGraph decision node** → either:

* **Weather path**:

  1. `weather_node` calls OpenWeatherMap API.
  2. Raw weather data is passed to `llm_processor` for formatting and summarization.
  3. Optionally log/evaluate response in LangSmith.

* **RAG path**:

  1. `rag_node` queries Qdrant to retrieve top-K document chunks.
  2. Retrieved chunks are compiled and passed to `llm` with a `system_prompt` for instruction-following summarization.
  3. LLM output will be given added to assistant.

**Shared steps**:

* Evaluation: LangSmith evaluates LLM outputs, logs results.
* Telemetry: metrics recorded (latency, token usage, retrieval stats).

---