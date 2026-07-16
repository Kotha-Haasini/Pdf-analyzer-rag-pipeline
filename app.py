import os
import uuid

import gradio as gr
import chromadb
import google.generativeai as genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ==========================
# Gemini API
# ==========================
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
llm = genai.GenerativeModel("gemini-2.5-flash")

# ==========================
# Embedding Model
# ==========================
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded!")

# ==========================
# ChromaDB
# ==========================
client = chromadb.Client()
collection = client.get_or_create_collection("rag_docs")

# ==========================
# Extract PDF Text
# ==========================
def extract_text(pdf):
    reader = PdfReader(pdf.name)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


# ==========================
# Split into Chunks
# ==========================
def chunk_text(text, size=300):
    return [text[i:i + size] for i in range(0, len(text), size)]


# ==========================
# Upload & Index PDF
# ==========================
def upload_pdf(pdf):
    global collection

    if pdf is None:
        return "Please upload a PDF."

    text = extract_text(pdf)

    if text.strip() == "":
        return "No text found in PDF."

    chunks = chunk_text(text)

    print(f"Chunks Created: {len(chunks)}")

    embeddings = embedder.encode(chunks).tolist()

    try:
        client.delete_collection("rag_docs")
    except:
        pass

    collection = client.get_or_create_collection("rag_docs")

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[str(uuid.uuid4()) for _ in chunks]
    )

    return f"✅ PDF Indexed Successfully ({len(chunks)} chunks)"


# ==========================
# Ask Question
# ==========================
def ask(question):
    global collection

    if question.strip() == "":
        return "Please enter a question."

    query_embedding = embedder.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    documents = results.get("documents", [])

    if not documents or len(documents[0]) == 0:
        return "I couldn't find the answer in the document."

    context = "\n".join(documents[0])

    context = context[:4000]

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the context below.

If the answer is not found, reply exactly:

I couldn't find the answer in the document.

Context:
{context}

Question:
{question}
"""

    response = llm.generate_content(prompt)

    return response.text


# ==========================
# Gradio UI
# ==========================
with gr.Blocks() as demo:

    gr.Markdown("# 📄 RAG PDF Chatbot")

    pdf = gr.File(label="Upload PDF")

    upload_btn = gr.Button("Index PDF")

    status = gr.Textbox(label="Status")

    upload_btn.click(
        fn=upload_pdf,
        inputs=pdf,
        outputs=status
    )

    question = gr.Textbox(label="Ask a Question")

    ask_btn = gr.Button("Ask")

    answer = gr.Textbox(
        label="Answer",
        lines=10
    )

    ask_btn.click(
        fn=ask,
        inputs=question,
        outputs=answer
    )


# ==========================
# Launch
# ==========================
demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
