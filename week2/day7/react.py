
import os
import json
import re
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-120b"

MAX_STEPS = 5

def check_weather(city: str):
    """Return dummy weather information for a city."""

    weather_data = {
        "new delhi": {
            "temperature": 20,
            "rain_probability": 60
        },
        "bangalore": {
            "temperature": 9,
            "rain_probability": 30
        },
        "patna": {
            "temperature": 22,
            "rain_probability": 70
        }
    }

    return weather_data.get(
        city.lower(),
        {"error": "City not found"}
    )


def calculate(n: float, m: float):
    """Add two numbers."""

    return {
        "result": n + m
    }

tools = {
    "check_weather": check_weather,
    "calculate": calculate
}

system_prompt = """
You are a ReAct AI Agent.

You have access to these tools:

1. check_weather(city)
2. calculate(n, m)

IMPORTANT RULES:

1. You MUST use check_weather whenever the
   user asks about weather.

2. You MUST NOT provide weather information
   without calling check_weather first.

3. Never invent temperature or rain probability.

4. Call only ONE tool at a time.

5. After calling a tool, STOP and wait
   for the Observation.

6. Use the Observation to generate your answer.

7. Never use placeholders like [temperature].

FORMAT:

Thought: I need to check the weather.

Action: check_weather("New Delhi")

After receiving Observation:

Thought: I have received the weather information.

Final Answer: Give the actual answer using
the Observation.
"""

def execute_tool(tool_name, tool_input):

    try:
        if tool_name == "check_weather":
            city = tool_input.strip().strip('"').strip("'")
            return tools[tool_name](city)

        elif tool_name == "calculate":
            numbers = [
                float(x.strip())
                for x in tool_input.split(",")
            ]
            if len(numbers) != 2:
                return {"error": "Calculator needs two numbers"}
            return tools[tool_name](*numbers)

        else:
            return {"error": "Tool not found"}

    except Exception as e:
        return {"error": str(e)}

def run_agent(question):
    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": question
        }
    ]

    for step in range(MAX_STEPS):
        print("\n" + "=" * 45)
        print(f"STEP {step + 1}")
        print("=" * 45)

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0
            )

            answer = response.choices[0].message.content or ""

        except Exception as e:
            print("LLM API Error:", e)
            return

        print("\nAgent:")
        print(answer)

        if "Final Answer:" in answer:
            print("\nAgent completed successfully!")
            return
        
        match = re.search(
            r'Action:\s*(\w+)\((.*?)\)',
            answer,
            re.DOTALL
        )

        if not match:
            print("\nNo valid action found.")
            return

        tool_name = match.group(1)
        tool_input = match.group(2).strip()

        print("\nExecuting tool:", tool_name)

        observation = execute_tool(
            tool_name,
            tool_input
        )

        print("Observation:", observation)

        messages.append({
            "role": "assistant",
            "content": answer
        })

        messages.append({
            "role": "user",
            "content": "Observation: " + json.dumps(observation)
        })

    print("\nMaximum steps reached. Agent stopped.")

if __name__ == "__main__":

    prompt = """
    What is the weather in Delhi?
    Should I carry an umbrella if the
    chance of rain is above 50%?
    """

    run_agent(prompt)
