import os
import json

from dotenv import load_dotenv
from openai import OpenAI
from fastapi import HTTPException, FastAPI
from pydantic import BaseModel, Field


#Configuration

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("API key is not found")

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)

app = FastAPI(title="LLM Chat with Chat Memory")

memory_file = "chat_memory.json"
max_memory = 50


#Load Memory

def load_memory():

    if os.path.exists(memory_file):
        with open(memory_file, "r", encoding="utf-8") as file:
            return json.load(file)

    return []


chat_memory = load_memory()


#Save Memory

def save_memory():

    with open(memory_file, "w", encoding="utf-8") as file:
        json.dump(chat_memory, file, indent=4)


#Request Model

class ChatRequest(BaseModel):
    question: str = Field(min_length=1)


#Chat API

@app.post("/chat")
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    
    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant who gives clear answers."
        },
        *chat_memory,
        {
            "role": "user",
            "content": question
        }
    ]

    try:

        response = client.chat.completions.create(
            model="openrouter/free",
            temperature=0.9,
            max_tokens=600,
            messages=messages
        )

        answer = response.choices[0].message.content

        if not answer:
            raise HTTPException(
                status_code=502,
                detail="AI returned an empty answer"
            )

        # Save user question
        chat_memory.append({
            "role": "user",
            "content": question
        })

        # Save AI answer
        chat_memory.append({
            "role": "assistant",
            "content": answer
        })

        # Keep only the latest 50 messages
        del chat_memory[:-max_memory]

        # Save to JSON file
        save_memory()

        return {
            "question": question,
            "answer": answer,
            "total_messages": len(chat_memory)
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# 6. Get Chat History

@app.get("/chat")
def get_messages():

    return {
        "history": chat_memory
    }


# 7. Clear Chat History

@app.delete("/chat")
def clear_messages():

    chat_memory.clear()
    save_memory()

    return {
        "message": "Chat memory is deleted"
    }
