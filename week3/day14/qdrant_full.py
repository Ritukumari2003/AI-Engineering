import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, MatchAny, PayloadSchemaType
from sentence_transformers import SentenceTransformer
from groq import Groq
import json

load_dotenv()

QDRANT_URL=os.getenv("QDRANT_URL")
QDRANT_API_KEY=os.getenv("QDRANT_API_KEY")
GROQ_API_KEY=os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY or not QDRANT_API_KEY:
    raise ValueError("API key not found!!")

# QDRANT CLIENT
qdrant_client=QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

print("CONNECTED TO QDRANT CLIENT")

# CREATE COLLECTIOM
COLLECTION_NAME="knowledge_filter"
EMBEDDING_SIZE=384

if qdrant_client.collection_exists(COLLECTION_NAME):
    print(f'DELETING THIS COLLECTION SINCE IT ALREADY EXISTS IN THE QDRANT: {COLLECTION_NAME}')
    qdrant_client.delete_collection(COLLECTION_NAME)

qdrant_client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDING_SIZE,
        distance=Distance.COSINE
    ),
)

print(f"COLLECTION '{COLLECTION_NAME}' HAS BEEN CREATED SUCCESSFULLY")
print(f"VECTOR SIZE: {EMBEDDING_SIZE}")
print("DISTANCE: COSINE")

# CREATE INDEXING
qdrant_client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="category",
    field_schema=PayloadSchemaType.KEYWORD,
)

# LOAD KNOWLEDGE    
with open("knowledge.json", 'r', encoding="utf-8") as f:
    documents = json.load(f)

print(f"Loaded {len(documents)} documents successfully")

# CREATE EMBEDDINGS 
print("LOADING EMBEDDING MODEL...")
qdrant_model=SentenceTransformer("all-MiniLM-L6-v2")
print("EMBEDDING MODEL LOADED SUCCESSFULLY..")
texts = [document["text"] for document in documents]
doc_embeddings=qdrant_model.encode(texts)

print(f"GENERATED {len(doc_embeddings)} embeddings")
print(f"EMBEDDING SIZE: {len(doc_embeddings[0])}")

# CREATE QDRANT POINTS 
points=[]

for i, embedding in enumerate(doc_embeddings):
    point=PointStruct(
        id=i+1,
        vector=embedding.tolist(),
        payload=documents[i]
    )
    points.append(point)

# UPLOAD TO QDRANT DB 
qdrant_client.upsert(
    collection_name=COLLECTION_NAME,
    points=points
)

print(f"UPLOADED {len(documents)} DOCUMENTS TO QDRANT..")

# SEARCH TOP MOST RELEVANT DATA FROM KNOWLEDGE BASE - RELEVANT TO QUERY
def retrieve(query, top_k=5):
    # CREATE QUERY EMBEDDING
    query_embedding=qdrant_model.encode(query)

    results=qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),  # QUERY VECTOR
        limit=top_k,
        with_payload=True,
    ).points

    return results

def retrieve_with_filter(query, query_filter=None, top_k=3):

    query_vector = qdrant_model.encode(query).tolist()

    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        query_filter=query_filter,
    ).points

    return results

# GROQ CLIENT AND MODEL
groq_client=Groq(api_key=GROQ_API_KEY)

print("CONNECTED TO GROQ CLIENT")

# GROQ MODEL
print("LOADING GROQ MODEL..")
groq_model="openai/gpt-oss-120b"
print("GROQ MODEL LOADED SUCCESSFULLY..")

# ASK LLM
def ask_llm(query, context):
    prompt=f'''
    Give the answer of the query only on the basis of the information provided in the given context.
    CONTEXT: {context}
    QUERY: {query}
    
    If the context doesn't contain the data relevant to query, say:
    "I don't have information related to the same."
    
    Do not hallucinate or create informations yourself.
    '''

    response=groq_client.chat.completions.create(
        model=groq_model,
        messages=[
            {
                "role":"user",
                "content":prompt
            },
        ]
    )
    return response.choices[0].message.content 

# FULL RAG PIPELINE
query="How much vacations do we have in whole year?"

query_filter = Filter(
    must=[
        FieldCondition(
            key="category",
            match=MatchAny(any=["reimbursement", "leave"])
        )
    ]
)

# GET SEARCH RESULTS
results = retrieve_with_filter(query, query_filter)

print("TOP RETREIVED DATA: ")
for result in results:
    print(f"SCORE: {result.score:.3f}")
    print(f'PAYLOAD: {result.payload["text"]}')


# Extract text from the search results
context = "\n".join(
    result.payload["text"]
    for result in results
)

answer = ask_llm(query, context)

print("\nFinal Answer:")
print(answer)









