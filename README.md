# Policy and Contract Q&A (Citation-Grounded RAG)

A local-embedding Retrieval-Augmented Generation (RAG) application built with Python and Streamlit for answering questions about policies and contracts with strict page-level citations and hallucination guardrails.

## Architecture
- **PDF Extraction:** `pypdf` (page-by-page text extraction preserving page numbers)
- **Chunking:** ~380 words (~500 tokens) with 60-word overlap
- **Local Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim normalized)
- **Vector Store:** `faiss-cpu` (`IndexFlatIP` for exact cosine similarity)
- **LLM Generation:** Gemini (`gemini-3.5-flash-lite`) with `temperature=0.0` and strict grounding prompt
- **Hallucination Guardrails:** Dual check—cosine similarity threshold (`0.30`) + model-level refusal (`"Not found in document"`)

## Setup & Run Locally
1. Clone the repo and enter the folder: `cd policy-contract-qa`
2. Create and activate a virtual environment: `python3 -m venv venv && source venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and add your `GEMINI_API_KEY`
5. Run the app: `./venv/bin/python -m streamlit run app.py`

## Evaluation Results (`evaluate.py`)
Tested on `docs/apache_license.pdf` across 15 questions (10 answerable, 5 out-of-scope):
- **Answerable Accuracy:** 10/10 (100%)
- **Unanswerable Refusal:** 5/5 (100%)
- **Hallucination Rate:** 0/5 (0%)
- **Overall Pass Rate:** 15/15 (100%)
