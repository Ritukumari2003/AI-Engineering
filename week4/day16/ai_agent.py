# 1. IMPORT REQUIRED LIBRARIES

import os
import json

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from groq import Groq
from tavily import TavilyClient

# 2. Load Environment 

load_dotenv()

GROQ_API_KEY=os.getenv("GROQ_API_KEY")
TAVILY_API_KEY=os.getenv("TAVILY_API_KEY")

# 3. Create Client 
groq=Groq(api_key=GROQ_API_KEY)
tavily=TavilyClient(api_key=TAVILY_API_KEY)

# 4. Create tools 

def web_search(query: str) -> str:
    try:
        response=tavily.search(
            query=query,
            max_results=3,
            search_depth="basic"
        )
        results=[]

        for result in response["results"]:
            results.append(
                f"Title: {result["title"]}\n"
                f"URL: {result["url"]}\n"
                f"Content: {result["content"]}\n"
            )
        return "\n\n".join(results)
    except Exception as e:
        return f"Search failed: {e}"

def calculate(expression: str) -> str:
    """Perform a mathematical calculation."""

    try:
        return str(
            eval(
                expression,
                {"__builtins__": {}},
                {}
            )
        )
    except Exception as e:
        return f"Calculation failed: {e}"

# 5. Tool Registry 

AVAILABLE_TOOLS={
    "web_search": web_search,
    "calculate": calculate
}

# 6. Tool definition for llm

tools = [

    {
        "type": "function",  # what is this tool. it is a python function
        "function": {   #actual definition 
            "name": "web_search",  # name llm will use while calling the tool

            "description": (  # when should this function be used. this is for llm
                "Search the web for current information, "
                "news, recent events, prices, statistics, "
                "or facts that may have changed."
            ),

            "parameters": {  # what does the function take as agruements
                "type": "object",  # arguements should be json object

                "properties": {  #actual arguement that function expects
                    "query": {
                        "type": "string",  #data type of the query
                        "description": (
                            "A specific and concise "
                            "web search query."
                        )
                    }
                },

                "required": ["query"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "calculate",

            "description": (
                "Perform mathematical calculations "
                "such as percentages, multiplication, "
                "division, or arithmetic."
            ),

            "parameters": {
                "type": "object",

                "properties": {
                    "expression": {
                        "type": "string",
                        "description": (
                            "A mathematical expression "
                            "such as '2500 * 0.15'."
                        )
                    }
                },

                "required": ["expression"]
            }
        }
    }
]

# 7. Agent Instructions

SYSTEM_PROMPT='''
You are a research assistant.
Rules:
1. Use web_search for searching the current or changing informations.
2. Use calculator for doing maths calculations.
3. You may use multiple times.
4. When you have enough information, answer the user.
5. Include useful source urls for web search results.
'''

# 8. Agent Loop 

def run_agent(query: str, max_iterations: int=5):

    messages=[
        {
            "role":"system",
            "content":SYSTEM_PROMPT
        },
        {
            "role":"user",
            "content":query
        }
    ]

    for iteration in range(max_iterations):
        print(f"\n Iteration: {iteration+1}")

        response = groq.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        message=response.choices[0].message

        messages.append(message)

        if not message.tool_calls:
            print("\nFinal answer: ")
            print(message.content)

            return message.content 

        print(
            f"LLM requested "
            f"{len(message.tool_calls)} tool(s)"
        )

        for tool_call in message.tool_calls:
            tool_name=tool_call.function.name
            arguments=json.loads(
                tool_call.function.arguments
            )

            print(f"Tool: {tool_name}")
            print(f"Arguments: {arguments}")

            if tool_name not in AVAILABLE_TOOLS:
                result=(
                    f"Unknown tool: {tool_name}"
                )
            else:
                result=AVAILABLE_TOOLS[tool_name](**arguments)
                print("Tool result received.")

            messages.append({
                "role":"tool",
                "tool_call_id":tool_call.id,
                "content": result
            })

    print("Maximum iterations reached.")
    return (
        "I couldn't complete the task "
        "within the iteration limit."
    )

if __name__ == "__main__":

    print("=" * 60)
    print("AI RESEARCH AGENT")
    print("=" * 60)

    question = input("\nAsk me anything: ")

    run_agent(question)
