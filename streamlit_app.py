import streamlit as st
from pathlib import Path
import shutil

from multimodal import MultiPDFRAG


# =========================================================
# CONFIG
# =========================================================

st.set_page_config(
    page_title="Multimodal PDF RAG",
    layout="wide"
)

FOLDER_PATH = Path(r"C:\Users\Anviam104\Desktop\Image_rag\kech2dd")
UPLOAD_PATH = Path("uploaded_pdfs")

UPLOAD_PATH.mkdir(exist_ok=True)


# =========================================================
# BUILD RAG (cached)
# =========================================================

@st.cache_resource
def build_rag(folder):
    return MultiPDFRAG(folder)


# =========================================================
# HEADER
# =========================================================

st.title("📚 Multimodal PDF RAG (Text + Images)")
st.caption("Ask questions about PDFs and automatically retrieve the most relevant image.")


# =========================================================
# UPLOAD PDFs
# =========================================================

st.subheader("📤 Upload PDFs")

uploaded_files = st.file_uploader(
    "Select PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Ingest Uploaded PDFs"):

    shutil.rmtree(UPLOAD_PATH, ignore_errors=True)
    UPLOAD_PATH.mkdir()

    for file in uploaded_files:
        with open(UPLOAD_PATH / file.name, "wb") as f:
            f.write(file.read())

    with st.spinner("Indexing PDFs..."):
        st.session_state.rag = build_rag(UPLOAD_PATH)

    st.success("Uploaded PDFs indexed successfully!")


# =========================================================
# EXISTING FOLDER
# =========================================================

st.subheader("📂 Use Existing Folder")

if st.button("Use PDFs From Local Folder"):

    with st.spinner("Indexing folder..."):
        st.session_state.rag = build_rag(FOLDER_PATH)

    st.success("Folder indexed successfully!")


# =========================================================
# QUESTION SECTION
# =========================================================

st.divider()

query = st.text_input("Ask a question about the PDFs")

if st.button("Ask") and query:

    if "rag" not in st.session_state:
        st.warning("Please ingest PDFs first")
        st.stop()

    with st.spinner("Retrieving answer..."):

        # IMPORTANT: return docs for image retrieval
        answer, docs = st.session_state.rag.ask(query, return_docs=True)


    # =====================================================
    # TEXT ANSWER
    # =====================================================

    st.markdown("## 🧠 Answer")
    st.write(answer)


    # =====================================================
    # IMAGE RETRIEVAL (TOP-1 ONLY)
    # =====================================================

    st.divider()
    st.markdown("## 📸 Retrieved Image")

    image_docs = [d for d in docs if d.metadata["type"] == "image"]

    if image_docs:

        # take BEST match only
        best_doc = image_docs[0]

        img = st.session_state.rag.get_image(
            best_doc.metadata["image_id"]
        )

        st.image(
            img,
            caption=f"Best match → {best_doc.metadata['image_id']}",
            width=650
        )

    else:
        st.info("No image retrieved for this query.")
