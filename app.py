from pathlib import Path

import numpy as np
import streamlit as st
from google import genai

client = genai.Client()  # reads GEMINI_API_KEY


def load_chunks():
    chunks = []

    for file in Path("docs").glob("*.txt"):
        text = file.read_text(encoding="utf-8")

        # DEBUG: Check document loading
        print("File name:", file.name)
        print("Document content:", text)
        print("Content length:", len(text))

        for i in range(0, len(text), 600):
            chunks.append(text[i:i + 800])

    print("Total chunks created:", len(chunks))

    return chunks


def embed(text):
    result = client.models.embed_content(model="gemini-embedding-2", contents=text)
    return np.array(result.embeddings[0].values)

@st.cache_resource
def build_index():
    chunks = load_chunks()

    print("Chunks:", len(chunks))

    vectors = np.array([embed(c) for c in chunks])

    print("Vectors shape:", vectors.shape)

    return chunks, vectors



def answer(question):
    chunks, vectors = build_index()
    q = embed(question)
    scores = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    best = [chunks[i] for i in scores.argsort()[::-1][:3]]
    prompt = (
        "Answer only from this context. If it is not there, say you don't know.\n"
        f"Context: {best}\nQuestion: {question}"
    )
    return client.models.generate_content(
        model="gemini-3.5-flash-lite", contents=prompt
    ).text


st.title("My RAG Assistant")
question = st.text_input("Ask a question")
if question:
    st.write(answer(question))
    