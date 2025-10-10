import os
import json
from pathlib import Path
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.schema import HumanMessage
from langchain.memory import ConversationBufferMemory
from supabase import create_client, Client

# ----------------------------------------------------
# 1️⃣ Load Environment Variables
# ----------------------------------------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")

if not all([groq_api_key, supabase_url, supabase_key]):
    raise RuntimeError("❌ Missing one or more required environment variables")

# ----------------------------------------------------
# 2️⃣ Initialize Supabase + FastAPI
# ----------------------------------------------------
supabase: Client = create_client(supabase_url, supabase_key)
app = FastAPI(title="Prospero Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://your-frontend-url.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# ----------------------------------------------------
# 3️⃣ Load Local Data (Schools, Universities, Skills)
# ----------------------------------------------------
DATA_DIR = Path("./data")
def load_json(name):
    path = DATA_DIR / name
    return json.load(open(path, encoding="utf-8")) if path.exists() else []

schools_data = load_json("schools.json")
universities_data = load_json("universities.json")
skills_data = load_json("skills.json")

# ----------------------------------------------------
# 4️⃣ LLM Config
# ----------------------------------------------------
chat_model = ChatGroq(
    api_key=groq_api_key,
    model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
    temperature=0.7
)

# ----------------------------------------------------
# 5️⃣ Pydantic Models
# ----------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    user_id: str

class ChatResponse(BaseModel):
    answer: str
    session_id: str
    response_type: str = "text"
    top_resources: list = []
    skill: str = ""
    steps: list = []

# ----------------------------------------------------
# 6️⃣ Helper Functions
# ----------------------------------------------------
def search_schools(q): 
    return [s for s in schools_data if q.lower() in s.get("name", "").lower()][:5]

def search_universities(q): 
    return [u for u in universities_data if q.lower() in u.get("name", "").lower()][:5]

def search_skills(q): 
    for s in skills_data:
        if q.lower() in s.get("name", "").lower():
            return s
    return None

# ----------------------------------------------------
# 7️⃣ API Routes
# ----------------------------------------------------
@app.get("/")
def home():
    return {"status": "✅ Prospero backend is running successfully"}

@app.get("/sessions/{user_id}")
def get_sessions(user_id: str):
    res = supabase.table("chat_sessions").select("*").eq("user_id", user_id).order("created_at", desc=False).execute()
    return res.data or []

@app.get("/messages/{session_id}")
def get_messages(session_id: str):
    res = supabase.table("chat_messages").select("*").eq("session_id", session_id).order("created_at", desc=True).execute()
    return res.data or []

# ----------------------------------------------------
# 8️⃣ Chat Endpoint with Persistent Memory
# ----------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    msg = req.message.strip()
    user_id = req.user_id.strip()
    if not user_id:
        return {"error": "Missing user_id"}

    # 🔹 Create session if not exists
    if not req.session_id:
        title = msg[:40] or "New Chat"
        new_session = supabase.table("chat_sessions").insert({
            "user_id": user_id,
            "title": title,
            "created_at": datetime.utcnow().isoformat()
        }).execute()
        session_id = new_session.data[0]["id"]
    else:
        session_id = req.session_id

    # ----------------------------------------------------
    # 🧠 Step 1: Load full conversation history (persistent memory)
    # ----------------------------------------------------
    history_res = supabase.table("chat_messages") \
    .select("*") \
    .eq("session_id", session_id) \
    .order("created_at") \
    .execute()
    memory = ConversationBufferMemory(return_messages=True)

    if history_res.data:
        for m in history_res.data:
            role = m.get("role")
            content = m.get("content", "")
            if role == "user":
                memory.chat_memory.add_user_message(content)
            elif role == "assistant":
                memory.chat_memory.add_ai_message(content)

    # ----------------------------------------------------
    # 🧾 Step 2: Save user message
    # ----------------------------------------------------
    supabase.table("chat_messages").insert({
        "session_id": session_id,
        "role": "user",
        "content": msg,
        "created_at": datetime.utcnow().isoformat()
    }).execute()

    # ----------------------------------------------------
    # 🔍 Step 3: Check local data
    # ----------------------------------------------------
    if "school" in msg.lower():
        results = search_schools(msg)
        if results:
            ans = "Here are some schools 🏫:\n" + "\n".join([f"- {r['name']} ({r['location']})" for r in results])
            supabase.table("chat_messages").insert({
                "session_id": session_id,
                "role": "assistant",
                "content": ans,
                "created_at": datetime.utcnow().isoformat()
            }).execute()
            return ChatResponse(answer=ans, session_id=session_id, top_resources=results)

    if any(k in msg.lower() for k in ["university", "college"]):
        results = search_universities(msg)
        if results:
            ans = "Here are some universities 🎓:\n" + "\n".join([f"- {r['name']} ({r['location']})" for r in results])
            supabase.table("chat_messages").insert({
                "session_id": session_id,
                "role": "assistant",
                "content": ans,
                "created_at": datetime.utcnow().isoformat()
            }).execute()
            return ChatResponse(answer=ans, session_id=session_id, top_resources=results)

    skill = search_skills(msg)
    if skill:
        steps = skill.get("steps", [])
        ans = f"Here’s a roadmap for {skill['name']} 📘:\n" + "\n".join([f"{i+1}️⃣ {s}" for i, s in enumerate(steps)])
        supabase.table("chat_messages").insert({
            "session_id": session_id,
            "role": "assistant",
            "content": ans,
            "created_at": datetime.utcnow().isoformat()
        }).execute()
        return ChatResponse(answer=ans, session_id=session_id, skill=skill["name"], steps=steps)

    # ----------------------------------------------------
    # 🤖 Step 4: Generate LLM Response (with full memory)
    # ----------------------------------------------------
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


    # Combine history + current message
    messages = memory.chat_memory.messages + [HumanMessage(content=msg)]
    messages.insert(0, HumanMessage(content=system_prompt))

    # Generate AI reply
    response = chat_model.invoke(messages)
    memory.chat_memory.add_user_message(msg)
    memory.chat_memory.add_ai_message(response.content)

    # ----------------------------------------------------
    # 💾 Step 5: Save assistant reply
    # ----------------------------------------------------
    supabase.table("chat_messages").insert({
        "session_id": session_id,
        "role": "assistant",
        "content": response.content,
        "created_at": datetime.utcnow().isoformat()
    }).execute()

    return ChatResponse(answer=response.content, session_id=session_id)
