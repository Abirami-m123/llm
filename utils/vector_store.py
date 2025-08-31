# utils/vector_store.py

import os
import openai
from typing import List
from uuid import uuid4
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# ✅ Correct way to fetch variables from .env
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
PINECONE_REGION = os.getenv("PINECONE_REGION")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# 🔐 Set OpenAI API Key
openai.api_key = OPENAI_API_KEY

# ✅ Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)

# ✅ Create index if not exists
if PINECONE_INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=3072,  # text-embedding-3-large uses 3072 by default
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region=PINECONE_REGION)
    )

# Initialize index reference
index = pc.Index(PINECONE_INDEX_NAME)

# Embedding model name
EMBED_MODEL = "text-embedding-3-large"

# 📌 Text chunking
def split_text(text: str, max_tokens=300) -> List[str]:
    sentences = text.split('. ')
    chunks, chunk = [], ""
    for sentence in sentences:
        if len(chunk) + len(sentence) < max_tokens:
            chunk += sentence + ". "
        else:
            chunks.append(chunk.strip())
            chunk = sentence + ". "
    if chunk:
        chunks.append(chunk.strip())
    return chunks

# 📌 Embedding texts with OpenAI
def embed_texts(texts: List[str]) -> List[List[float]]:
    response = openai.embeddings.create(input=texts, model=EMBED_MODEL)
    return [e.embedding for e in response.data]

# 📌 Upsert text chunks to Pinecone
def upsert_chunks_to_pinecone(text: str, namespace: str = "default") -> List[str]:
    chunks = split_text(text)
    vectors = embed_texts(chunks)
    ids = [str(uuid4()) for _ in chunks]
    index.upsert(
        vectors=[(ids[i], vectors[i], {"text": chunks[i]}) for i in range(len(chunks))],
        namespace=namespace
    )
    return chunks

# 📌 Query Pinecone for relevant chunks
def get_similar_chunks(text: str, questions: List[str]) -> List[str]:
    upsert_chunks_to_pinecone(text)
    results = []
    for q in questions:
        query_emb = embed_texts([q])[0]
        res = index.query(vector=query_emb, top_k=3, include_metadata=True, namespace="default")
        top_chunks = [match['metadata']['text'] for match in res['matches']]
        results.append(" ".join(top_chunks))
    return results
