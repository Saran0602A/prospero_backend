import os
import json
import uuid
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.schema import HumanMessage, AIMessage
from langchain.memory import ConversationBufferMemory

from supabase import create_client, Client  # supabase-py

# --- Load environment variables ---
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")

if not groq_api_key:
    raise RuntimeError("Missing GROQ_API_KEY in .env")
if not supabase_url or not supabase_key:
    raise RuntimeError("Missing SUPABASE_URL or SUPABASE_KEY in .env")

# Supabase client
supabase: Client = create_client(supabase_url, supabase_key)

app = FastAPI(title="Prospero Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Chat model ---
chat_model = ChatGroq(
    api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile",
    temperature=0.2
)

# --- Data ---
DATA_DIR = Path("./data")
schools_file = DATA_DIR / "schools.json"
universities_file = DATA_DIR / "universities.json"
skills_file = DATA_DIR / "skills.json"


def load_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []


schools_data = load_json(schools_file)
universities_data = load_json(universities_file)
skills_data = load_json(skills_file)

# --- Pydantic models ---
class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    user_id: str | None = None  # optional now


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    response_type: str = "text"
    top_resources: list = []
    skill: str = ""
    steps: list = []


# --- Search helpers ---
def search_schools(query: str):
    return [
        s for s in schools_data
        if query.lower() in s.get("name", "").lower() or query.lower() in s.get("location", "").lower()
    ][:5]


def search_universities(query: str):
    return [
        u for u in universities_data
        if query.lower() in u.get("name", "").lower() or query.lower() in u.get("location", "").lower()
    ][:5]


def search_skills(query: str):
    for skill in skills_data:
        if query.lower() in skill.get("name", "").lower():
            return skill
    return None


sessions_memory = {}


def get_session_memory(session_id: str):
    if session_id not in sessions_memory:
        sessions_memory[session_id] = ConversationBufferMemory(return_messages=True)
    return sessions_memory[session_id]


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    user_msg = req.message.strip()

    # 1️⃣ choose user_id (fallback to guest)
    if not req.user_id or req.user_id.strip() == "":
        user_id = f"guest_{uuid.uuid4()}"
    else:
        user_id = req.user_id

    # 2️⃣ get or create a session in DB
    if not req.session_id:
        new_session = supabase.table("chat_sessions").insert({
            "user_id": user_id,
            "title": user_msg[:30]
        }).execute()
        session_id = new_session.data[0]["id"]  # real uuid
    else:
        session_id = req.session_id

    # 3️⃣ save user message in DB
    supabase.table("chat_messages").insert({
        "session_id": session_id,
        "role": "user",
        "content": user_msg
    }).execute()

    # 4️⃣ handle local data first
    if "school" in user_msg.lower():
        results = search_schools(user_msg)
        if results:
            answer_text = "Here are some schools you might like 🏫:\n" + "\n".join(
                [f"- **{r.get('name','')}** ({r.get('location','')})" for r in results]
            ) + "\nLet me know if you need more help! 😊🙏"
            supabase.table("chat_messages").insert({
                "session_id": session_id,
                "role": "assistant",
                "content": answer_text
            }).execute()
            return ChatResponse(
                answer=answer_text,
                session_id=session_id,
                response_type="schools",
                top_resources=results
            )

    if "university" in user_msg.lower() or "college" in user_msg.lower():
        results = search_universities(user_msg)
        if results:
            answer_text = "Here are some universities/colleges you might like 🎓:\n" + "\n".join(
                [f"- **{r.get('name','')}** ({r.get('location','')})" for r in results]
            ) + "\nLet me know if you need more help! 😊🙏"
            supabase.table("chat_messages").insert({
                "session_id": session_id,
                "role": "assistant",
                "content": answer_text
            }).execute()
            return ChatResponse(
                answer=answer_text,
                session_id=session_id,
                response_type="universities",
                top_resources=results
            )

    skill = search_skills(user_msg)
    if skill:
        steps_text = "\n".join([f"{i+1}️⃣ {step}" for i, step in enumerate(skill.get("steps", []))])
        answer_text = f"Here’s a roadmap for **{skill['name']}** 📚:\n{steps_text}\nLet me know if you need more help! 😊🙏"
        supabase.table("chat_messages").insert({
            "session_id": session_id,
            "role": "assistant",
            "content": answer_text
        }).execute()
        return ChatResponse(
            answer=answer_text,
            session_id=session_id,
            response_type="skills",
            skill=skill['name'],
            steps=skill.get("steps", [])
        )

    # 5️⃣ General chat (Groq + memory)
    memory = get_session_memory(session_id)
    history = memory.load_memory_variables({}).get("history", [])

    messages = []
    for m in history:
        if isinstance(m, (HumanMessage, AIMessage)):
            messages.append(m)

    # System prompt
    system_prompt = """You are Prospero – a friendly Indian educational guide chatbot 🇮🇳.
Use simple Indian-English with minimal emojis 😊🙏.
- Always check provided local data first (schools, universities, skills).
- If giving roadmaps/guidance, show step-by-step like 1️⃣ 2️⃣ 3️⃣ or arrows ➡️.
- If asked for schools/universities, provide up to 5 relevant options from the data.
- Make key names bold instead of using "*" marks. 
- End every reply with: making a new line to write "Let me know if you need more help! 😊🙏".
- Always be friendly and polite.
- If you don't know the answer, say "I'm not sure about that, but I'm here to help with educational guidance! 😊🙏".
- Keep responses concise and to the point.
- If the user asks for your name, respond with "I'm Prospero, your educational guide chatbot! ".
- If the user asks for your creator, respond with "I was created by the Saran and with his assistants! 😊".
"""
    messages.append(HumanMessage(content=f"{system_prompt}\nUser: {user_msg}"))

    response = chat_model.invoke(messages)

    memory.chat_memory.add_user_message(user_msg)
    memory.chat_memory.add_ai_message(response.content)

    # save assistant reply
    supabase.table("chat_messages").insert({
        "session_id": session_id,
        "role": "assistant",
        "content": response.content
    }).execute()

    return ChatResponse(
        answer=response.content,
        session_id=session_id,
        response_type="text"
    )


@app.get("/")
async def root():
    return {"status": "ok"}
