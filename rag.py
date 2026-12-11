import os
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from ingest import get_embedding_model

load_dotenv()

GEMINI_MODEL = "gemini-3.5-flash-lite"
SIMILARITY_THRESHOLD = 0.30  # Decline if best chunk is below this cosine similarity


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file.")
    return genai.Client(api_key=api_key)


def retrieve_chunks(query: str, index, chunks_metadata: list[dict], top_k: int = 4) -> list[dict]:
    """Embed the user query locally and retrieve the top_k most similar chunks."""
    model = get_embedding_model()
    query_vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
    query_vec = np.array(query_vec, dtype="float32")

    k = min(top_k, len(chunks_metadata))
    scores, indices = index.search(query_vec, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        item = chunks_metadata[idx].copy()
        item["score"] = float(score)
        results.append(item)

    return results


def answer_question(query: str, index, chunks_metadata: list[dict]) -> dict:
    """
    Retrieve relevant passages and generate a strictly grounded answer.
    Returns 'Not found in document' if no passage matches closely enough
    or if the context does not contain the answer.
    """
    retrieved = retrieve_chunks(query, index, chunks_metadata, top_k=4)

    # Guardrail 1: Similarity threshold check
    if not retrieved or retrieved[0]["score"] < SIMILARITY_THRESHOLD:
        return {
            "answer": "Not found in document",
            "found": False,
            "sources": [],
            "reason": "No passage matched closely enough, so the app declined instead of guessing.",
        }

    # Format context passages with page numbers for the LLM
    context_blocks = []
    for i, chunk in enumerate(retrieved, start=1):
        context_blocks.append(
            f"[Passage {i} | Page {chunk['page']} | File: {chunk['source']}]\n{chunk['text']}"
        )
    context_text = "\n\n".join(context_blocks)

    system_instruction = (
        "You are a strict Policy and Contract Q&A assistant. "
        "Answer the user's question using ONLY the provided document passages. "
        "Rules:\n"
        "1. Do not use any outside knowledge or make assumptions.\n"
        "2. Always cite the page number(s) from the passage (e.g., 'According to Page 3...').\n"
        "3. If the answer is NOT explicitly stated in the provided passages, "
        "respond with EXACTLY: Not found in document\n"
        "4. Keep the answer concise, accurate, and directly grounded in the text."
    )

    user_prompt = f"Document Passages:\n{context_text}\n\nQuestion: {query}"

    client = get_gemini_client()
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,  # Deterministic, zero-creativity grounding
        ),
    )

    answer_text = (response.text or "").strip()

    # Guardrail 2: Model-level refusal check
    if "not found in document" in answer_text.lower():
        return {
            "answer": "Not found in document",
            "found": False,
            "sources": [],
            "reason": "The retrieved passages did not contain the answer to this question.",
        }

    return {
        "answer": answer_text,
        "found": True,
        "sources": retrieved,
        "reason": None,
    }
