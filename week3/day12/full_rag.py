import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer
import sys

load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key not found!!..")

client=Groq(api_key=my_api_key)
groq_model="openai/gpt-oss-120b"

def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

embed_model=SentenceTransformer("all-MiniLM-L6-v2") #384

knowledge_base = [
    "Employees receive 24 days of paid leave per year.",
   
    "Employees work from the office on Tuesday, Wednesday and Thursday. "
    "Monday and Friday are optional work-from-home days.",
   
    "Employees receive Rs 3000 per month for gym reimbursement.",
   
    "Employees can claim Rs 2000 per month for home internet.",
   
    "Employees have a 90 day notice period."
]
embeddings=embed_model.encode(knowledge_base)

print(sys.getsizeof(embeddings))

def retrieve(query_embedding):
    scores=[]
    for i,point in enumerate(embeddings):
        score=cosine_similarity(query_embedding,point)
        scores.append((score,knowledge_base[i]))
    scores.sort(reverse=True)
    return scores[0]


def ask_llm(question, context):

    sys_prompt=f"""answer in one line only. Answer only based on this context. do not hallucinate. Context: {context}"""
    system_message={
        "role": "system",
        "content": sys_prompt

    }
    message={
        "role": "user",
        "content": question
    }
    messages=[system_message, message]
    response=client.chat.completions.create(model=groq_model, messages=messages)
    answer=response.choices[0].message.content
    return answer

query="How much vacation do I have?"
query_embedding=embed_model.encode(query)

score, context=retrieve(query_embedding)

print(score)
print(context)

print(ask_llm(query,context))




