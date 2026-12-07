import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API Key Error")

client = Groq(api_key=my_api_key)
print('-----------------------')

model = "openai/gpt-oss-120b"

# SYSTEM 
message_system = {
    "role": "system",
    "content": "You are my brand manager"
}

message = {
    "role": "user",
    "content": "Can you suggest me some names for my new business"
}

messages = [message_system, message]

response = client.chat.completions.create(
    model=model,
    messages=messages,
    temperature=0.5             # TEMPRATURE - 0 by default
)

print(response)

print("-------------------------")
answer = response.choices[0].message.content
print(answer)