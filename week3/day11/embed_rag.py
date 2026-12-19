import os
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv
import numpy as np

from sentence_transformers import SentenceTransformer

def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


embed_model=SentenceTransformer("all-MiniLM-L6-v2") #384
text="Where is bengalore in India"

embeddings=embed_model.encode(text)
print(embeddings.shape)
print(embeddings[:10])

t1="There are 24 paid leaves"
t2="There are 24 vacation days"
t3="I like to eat pizza"

v1=embed_model.encode(t1)
v2=embed_model.encode(t2)
v3=embed_model.encode(t3)

print(cosine_similarity(v1,v2))
print(cosine_similarity(v1,v3))
