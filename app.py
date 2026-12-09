from pathlib import Path

import numpy as np
import streamlit as st
from google import genai

client = genai.Client()  # reads GEMINI_API_KEY


def load_chunks():
    chunks = []
    for file in Path("docs").glob("*.txt"):
        text = file.read_text(encoding="utf-8")
        for i in range(0, len(text), 600):
            chunks.append(text[i:i + 800])
    return chunks


def embed(text):
    result = client.models.embed_content(model="gemini-embedding-2", contents=text)
    return np.array(result.embeddings[0].values)


@st.cache_resource
def build_index():
    chunks = load_chunks()
    return chunks, np.array([embed(c) for c in chunks])


def search(query):
    chunks, vectors = build_index()
    q = embed(query)
    scores = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    return [chunks[i] for i in scores.argsort()[::-1][:3]]


def answer(question):
    query = question
    for attempt in range(2):
        if attempt == 0:
            rule = "If the context is not enough, reply only with SEARCH: <better query>."
        else:
            rule = "If the context is not enough, say you don't know."
        prompt = f"Answer only from the context. {rule}\nContext: {search(query)}\nQuestion: {question}"
        reply = client.models.generate_content(
            model="gemini-3.5-flash-lite", contents=prompt
        ).text.strip()
        if attempt == 0 and reply.startswith("SEARCH:"):
            query = reply.replace("SEARCH:", "").strip()
            continue
        return reply


st.title("My RAG Agent")
question = st.text_input("Ask a question")
if question:
    st.write(answer(question))