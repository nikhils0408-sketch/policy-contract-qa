import streamlit as st
from ingest import ingest_pdf
from rag import answer_question

st.set_page_config(page_title="Policy & Contract Q&A", page_icon="📄", layout="wide")

st.title("📄 Policy and Contract Q&A")
st.caption("Citation-grounded RAG with local embeddings (`all-MiniLM-L6-v2`) + Gemini")

# Initialize session state
if "index" not in st.session_state:
    st.session_state.index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar: Document Upload & Status
with st.sidebar:
    st.header("Document")
    uploaded_file = st.file_uploader("Upload a PDF policy or contract", type=["pdf"])

    if uploaded_file is not None:
        if st.session_state.doc_name != uploaded_file.name:
            with st.spinner("Parsing, chunking, and embedding locally..."):
                try:
                    index, chunks = ingest_pdf(uploaded_file, uploaded_file.name)
                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.session_state.doc_name = uploaded_file.name
                    st.session_state.messages = []
                    st.success(f"Indexed **{uploaded_file.name}** ({len(chunks)} chunks ready)")
                except Exception as e:
                    st.error(f"Failed to process PDF: {e}")
        else:
            st.success(f"**{st.session_state.doc_name}** indexed and ready ({len(st.session_state.chunks)} chunks)")

    st.caption("Pages are split into ~500-token overlapping chunks and indexed locally with FAISS.")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Main Area: Chat Interface
if st.session_state.index is None:
    st.info("👈 Upload a PDF document in the sidebar to start asking questions.")
else:
    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and not msg.get("found", True):
                st.warning(msg["content"])
                if msg.get("reason"):
                    st.caption(msg["reason"])
            else:
                st.markdown(msg["content"])

            if msg.get("sources"):
                with st.expander("📚 View Source Passages & Page Citations"):
                    for i, src in enumerate(msg["sources"], start=1):
                        st.markdown(
                            f"**Source {i} — Page {src['page']}** *(Similarity: {src['score']:.2f})*"
                        )
                        st.info(f"\"{src['text']}\"")

    # Chat input
    if prompt := st.chat_input("Ask about this document..."):
        if not prompt.strip():
            st.warning("Please enter a valid question.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Searching document and generating grounded answer..."):
                    try:
                        result = answer_question(
                            prompt, st.session_state.index, st.session_state.chunks
                        )
                        if result["found"]:
                            st.markdown(result["answer"])
                            with st.expander("📚 View Source Passages & Page Citations"):
                                for i, src in enumerate(result["sources"], start=1):
                                    st.markdown(
                                        f"**Source {i} — Page {src['page']}** *(Similarity: {src['score']:.2f})*"
                                    )
                                    st.info(f"\"{src['text']}\"")
                        else:
                            st.warning(result["answer"])
                            st.caption(result["reason"])

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": result["answer"],
                                "found": result["found"],
                                "sources": result["sources"],
                                "reason": result["reason"],
                            }
                        )
                    except Exception as e:
                        st.error(f"Error generating answer: {e}")
