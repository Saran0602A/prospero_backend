import os
import json
from pathlib import Path
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage, SystemMessage
from langchain.memory import ConversationBufferMemory
from supabase import create_client, Client

# ============================================================
# 1️⃣ Load Environment Variables
# ============================================================
load_dotenv()
google_api_key = os.getenv("GEMINI_API_KEY")
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_ANON_KEY")

if not all([google_api_key, supabase_url, supabase_key]):
    raise RuntimeError("❌ Missing environment variables (GEMINI_API_KEY, SUPABASE_URL, SUPABASE_ANON_KEY)")

# ============================================================
# 2️⃣ Initialize Supabase + FastAPI
# ============================================================
supabase: Client = create_client(supabase_url, supabase_key)
app = FastAPI(title="Prospero Chatbot")

# --- Allowed Origins (Update FRONTEND_URL in your Render/Cloudflare/Vercel env vars) ---
FRONTEND_URL = os.getenv("FRONTEND_URL", "https://prospero-pi.vercel.app")
CLOUDFLARE_URL = os.getenv("CLOUDFLARE_URL", "https://prospero.pages.dev")

origins = [
    "http://localhost:3000",
    "http://localhost:3001",
    FRONTEND_URL,
    CLOUDFLARE_URL,
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in origins if o],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# 3️⃣ Load Local Data Files
# ============================================================
DATA_DIR = Path("./data")

def load_json(name: str):
    path = DATA_DIR / name
    if not path.exists():
        print(f"⚠ Warning: {path} not found.")
        return []
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        print(f"❌ Error decoding {name}.")
        return []

schools_data = load_json("schools.json")
universities_data = load_json("universities.json")
skills_data = load_json("skills.json")

# ============================================================
# 4️⃣ LLM Configuration
# ============================================================
chat_model = ChatGoogleGenerativeAI(
    google_api_key=google_api_key,
    model="gemini-2.5-flash",
    temperature=0.0,
)

# ============================================================
# 5️⃣ Pydantic Models
# ============================================================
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

# ============================================================
# 6️⃣ Helper Functions
# ============================================================
def get_current_time_utc():
    return datetime.now(timezone.utc).isoformat()

def save_message_to_db(session_id: str, role: str, content: str):
    """Background-safe DB save."""
    try:
        supabase.table("chat_messages").insert({
            "session_id": session_id,
            "role": role,
            "content": content,
            "created_at": get_current_time_utc()
        }).execute()
    except Exception as e:
        print(f"⚠️ DB Save Error ({role}): {e}")

def search_schools(q: str):
    return [s for s in schools_data if q.lower() in s.get("name", "").lower()][:3]

def search_universities(q: str):
    return [u for u in universities_data if q.lower() in u.get("name", "").lower()][:3]

def search_skills(q: str):
    for s in skills_data:
        if q.lower() in s.get("name", "").lower():
            return s
    return None

# ============================================================
# 7️⃣ API Routes
# ============================================================
@app.get("/")
def root():
    return {"status": "✅ Prospero backend is live!", "environment": os.getenv("ENV", "production")}

@app.get("/sessions/{user_id}")
def get_sessions(user_id: str):
    try:
        res = supabase.table("chat_sessions").select("*").eq("user_id", user_id).order("created_at", desc=True).execute()
        return res.data or []
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching sessions: {e}")

@app.get("/messages/{session_id}")
def get_messages(session_id: str):
    try:
        res = supabase.table("chat_messages").select("*").eq("session_id", session_id).order("created_at", desc=True).execute()
        return res.data or []
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching messages: {e}")

# ============================================================
# 8️⃣ Chat Endpoint (Optimized for Deployment)
# ============================================================
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, background_tasks: BackgroundTasks):
    msg = req.message.strip()
    user_id = req.user_id.strip()
    session_id = req.session_id
    if not msg or not user_id:
        raise HTTPException(status_code=400, detail="message and user_id are required")

    current_time = get_current_time_utc()

    # --- Create new session if missing ---
    if not session_id:
        title = msg[:40].strip() or "New Chat"
        try:
            new_sess = supabase.table("chat_sessions").insert({
                "user_id": user_id,
                "title": title,
                "created_at": current_time,
            }).execute()
            session_id = new_sess.data[0]["id"]
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to create session: {e}")

    # --- Memory setup ---
    history_res = supabase.table("chat_messages") \
        .select("*") \
        .eq("session_id", session_id) \
        .order("created_at", desc=False) \
        .execute()

    memory = ConversationBufferMemory(return_messages=True)
    for m in history_res.data or []:
        if m["role"] == "user":
            memory.chat_memory.add_user_message(m["content"])
        else:
            memory.chat_memory.add_ai_message(m["content"])

    save_message_to_db(session_id, "user", msg)

    # --- Local data search first ---
    response_data = None
    if "school" in msg.lower():
        results = search_schools(msg)
        if results:
            ans = "Found these schools:\n" + "\n".join([f"- {r['name']} ({r['location']})" for r in results])
            response_data = ChatResponse(answer=ans, session_id=session_id, top_resources=results)

    elif any(k in msg.lower() for k in ["university", "college"]):
        results = search_universities(msg)
        if results:
            ans = "Found these universities:\n" + "\n".join([f"- {r['name']} ({r['location']})" for r in results])
            response_data = ChatResponse(answer=ans, session_id=session_id, top_resources=results)

    elif (skill := search_skills(msg)):
        steps = skill.get("steps", [])
        ans = f"Roadmap for {skill['name']}:\n" + "\n".join([f"{i+1}. {s}" for i, s in enumerate(steps[:3])])
        if len(steps) > 3:
            ans += "\n(More steps available...)"
        response_data = ChatResponse(answer=ans, session_id=session_id, skill=skill["name"], steps=steps)

    # --- Fast return if local data found ---
    if response_data:
        final = response_data.answer + "\n\nI can assist further."
        background_tasks.add_task(save_message_to_db, session_id, "assistant", final)
        response_data.answer = final
        return response_data

    # --- Otherwise use LLM ---
    system_prompt = """You are Prospero – a friendly Indian educational guide chatbot 🇮🇳.
- Check local data first (schools, universities, skills).
- Use numbered steps like 1️⃣, 2️⃣, 3️⃣ when giving roadmaps.
- Do not use '*' for bullets.
- End every reply with: "Let me know if you need more help! 😊🙏"
- If unknown, respond politely saying you're not sure but eager to help.
"""

    messages_for_llm = [SystemMessage(content=system_prompt)]
    messages_for_llm.extend(memory.chat_memory.messages)
    messages_for_llm.append(HumanMessage(content=msg))

    try:
        response = chat_model.invoke(messages_for_llm)
        ai_answer = response.content
    except Exception as e:
        print(f"LLM Error: {e}")
        ai_answer = "Sorry, I ran into an issue generating a response. Please try again."

    if not ai_answer.endswith("I can assist further."):
        ai_answer += "\n\nI can assist further."

    background_tasks.add_task(save_message_to_db, session_id, "assistant", ai_answer)
    return ChatResponse(answer=ai_answer, session_id=session_id)
