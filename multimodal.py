# =========================================================
# MULTIMODAL PDF RAG (WITH EMBEDDING DEBUG PRINTS)
# Text + Images + Diagrams
# UPDATED:
#   ✅ returns answer + docs
#   ✅ exposes get_image()
#   ✅ cleaner image ids
#   ✅ keeps ALL your original code
# =========================================================

import os
import io
import fitz
import torch
import numpy as np

from pathlib import Path
from PIL import Image
from dotenv import load_dotenv

from transformers import CLIPProcessor, CLIPModel
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from google import genai


# =========================================================
# ENV
# =========================================================

load_dotenv()

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", device)

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# ⭐ TURN ON/OFF EMBEDDING PRINTS HERE
DEBUG_EMB = True


# =========================================================
# LOAD CLIP
# =========================================================

clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
clip_model.eval()


# =========================================================
# DEBUG HELPER
# =========================================================

def debug_embedding(name, emb):
    if not DEBUG_EMB:
        return

    emb = np.array(emb)
    print("\n==============================")
    print(f"{name} EMBEDDING")
    print("Shape:", emb.shape)
    print("First 8 dims:", emb.flatten()[:100])
    print("L2 norm:", np.linalg.norm(emb))
    print("==============================\n")


# =========================================================
# 🔥 SAFE CLIP EMBEDDINGS
# =========================================================

class CLIPEmbeddings(Embeddings):

    @torch.no_grad()
    def embed_documents(self, texts):

        inputs = clip_processor(
            text=texts,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(device)

        feats = clip_model.get_text_features(**inputs)

        if hasattr(feats, "pooler_output"):
            feats = feats.pooler_output
        elif hasattr(feats, "text_embeds"):
            feats = feats.text_embeds
        elif isinstance(feats, (list, tuple)):
            feats = feats[0]

        feats = feats.cpu().numpy().astype("float32")

        for i, f in enumerate(feats):
            debug_embedding(f"TEXT CHUNK {i}", f)

        return feats


    @torch.no_grad()
    def embed_query(self, text):

        inputs = clip_processor(
            text=[text],
            truncation=True,
            return_tensors="pt"
        ).to(device)

        feats = clip_model.get_text_features(**inputs)

        if hasattr(feats, "pooler_output"):
            feats = feats.pooler_output
        elif hasattr(feats, "text_embeds"):
            feats = feats.text_embeds
        elif isinstance(feats, (list, tuple)):
            feats = feats[0]

        emb = feats.squeeze().cpu().numpy().astype("float32")

        debug_embedding("QUERY", emb)

        return emb


embedding_model = CLIPEmbeddings()


# =========================================================
# IMAGE HELPERS
# =========================================================

def fix_image(img):
    img = img.convert("RGB")
    if img.width < 32 or img.height < 32:
        img = img.resize((224, 224))
    return img


@torch.no_grad()
def embed_image(img, name="IMAGE"):

    img = fix_image(img)

    inputs = clip_processor(images=[img], return_tensors="pt").to(device)
    feats = clip_model.get_image_features(**inputs)

    if hasattr(feats, "pooler_output"):
        feats = feats.pooler_output
    elif hasattr(feats, "image_embeds"):
        feats = feats.image_embeds
    elif isinstance(feats, (list, tuple)):
        feats = feats[0]

    emb = feats.squeeze().cpu().numpy().astype("float32")

    debug_embedding(name, emb)

    return emb


# =========================================================
# PROCESS SINGLE PDF
# =========================================================

def process_pdf(pdf_path):

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    doc = fitz.open(pdf_path)

    docs = []
    images = {}

    filename = pdf_path.name

    for page_idx, page in enumerate(doc):

        text = page.get_text()

        # -------- TEXT --------
        if text.strip():

            base = Document(
                page_content=text,
                metadata={"type": "text", "page": page_idx, "source": filename}
            )

            chunks = splitter.split_documents([base])
            docs.extend(chunks)

        # -------- IMAGES --------
        for i, img in enumerate(page.get_images(full=True)):

            try:
                base = doc.extract_image(img[0])
                pil_img = Image.open(io.BytesIO(base["image"]))
            except:
                continue

            # ⭐ UPDATED: cleaner readable id
            image_id = f"{filename} | Page {page_idx+1} | Image {i+1}"

            pil_img = fix_image(pil_img)

            images[image_id] = pil_img

            docs.append(
                Document(
                    page_content=f"[IMAGE:{image_id}]",
                    metadata={
                        "type": "image",
                        "image_id": image_id,
                        "page": page_idx,
                        "source": filename
                    }
                )
            )

            # ⭐ keep debug embedding
            embed_image(pil_img, name=image_id)

    doc.close()

    return docs, images


# =========================================================
# PROCESS FOLDER
# =========================================================

def process_folder(folder_path):

    folder = Path(folder_path)

    all_docs = []
    all_images = []

    image_store = {}

    for pdf in folder.glob("*.pdf"):
        print("Processing:", pdf.name)

        docs, imgs = process_pdf(pdf)

        for d in docs:

            # -------- TEXT --------
            if d.metadata["type"] == "text":
                all_docs.append(d)

            # -------- IMAGE --------
            else:
                image_id = d.metadata["image_id"]
                img = imgs[image_id]

                emb = embed_image(img)

                image_store[image_id] = img

                all_docs.append(
                    Document(
                        page_content="",
                        metadata=d.metadata,
                        embedding=emb.tolist()   # ⭐ inject embedding directly
                    )
                )

    store = FAISS.from_documents(all_docs, embedding_model)

    return store, image_store



# =========================================================
# GEMINI ANSWER
# =========================================================

def ask_gemini(query, docs, image_store):

    parts = ["", query]

    for d in docs:
        if d.metadata["type"] == "text":
            parts.append(d.page_content)
        else:
            parts.append(image_store[d.metadata["image_id"]])

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=parts,
        config={"temperature": 0}
    )

    return response.text


# =========================================================
# MAIN CLASS
# =========================================================

class MultiPDFRAG:

    def __init__(self, folder_path):
        self.store, self.images = process_folder(folder_path)

    # ⭐ NEW: helper for Streamlit
    def get_image(self, image_id):
        return self.images.get(image_id)

    # ⭐ UPDATED: always return docs
    def ask(self, query, k=1, return_docs=False):

        docs = self.store.similarity_search(query, k=k)

        answer = ask_gemini(query, docs, self.images)

        # Always return both
        return answer, docs


# =========================================================
# TEST RUN
# =========================================================

if __name__ == "__main__":

    rag = MultiPDFRAG("pdfs")

    answer, docs = rag.ask("What abnormalities are seen in the chest x-ray?")

    print(answer)
