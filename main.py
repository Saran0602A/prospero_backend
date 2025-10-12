import os
import json
from pathlib import Path
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# 🚨 CORE LANGCHAIN COMPONENTS
from langchain_google_genai import ChatGoogleGenerativeAI, HarmCategory, HarmBlockThreshold
from langchain_google_genai.tool import GoogleSearchTool 
from langchain.schema import HumanMessage, SystemMessage
from langchain.memory import ConversationBufferMemory
from supabase import create_client, Client

# ----------------------------------------------------
# 1️⃣ Load Environment Variables
# ----------------------------------------------------
load_dotenv()
google_api_key = os.getenv("GEMINI_API_KEY") 
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_ANON_KEY")

if not all([google_api_key, supabase_url, supabase_key]):
    raise RuntimeError("❌ Missing one or more required environment variables (GEMINI_API_KEY, SUPABASE_URL, SUPABASE_ANON_KEY)")

# ----------------------------------------------------
# 2️⃣ Initialize Supabase + FastAPI
# ----------------------------------------------------
supabase: Client = create_client(supabase_url, supabase_key)
app = FastAPI(title="Prospero Chatbot")



app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://prospero-swart.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------------------
# 3️⃣ LLM Config - GROUNDING ENABLED
# ----------------------------------------------------
search_tool = GoogleSearchTool()

chat_model = ChatGoogleGenerativeAI(
    google_api_key=google_api_key,
    model="gemini-2.5-flash", 
    temperature=0.0, # Max speed, max factual determinism
    # Add the tool and safety settings
    tools=[search_tool],
    safety_settings={
        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    }
)

# ----------------------------------------------------
# 4️⃣ Pydantic Models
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
# 5️⃣ Helper Functions
# ----------------------------------------------------
def get_current_time_utc():
    return datetime.now(timezone.utc).isoformat()

# 🎯 Background function for non-blocking DB save
def save_message_to_db(session_id: str, role: str, content: str):
    """Saves a message to Supabase in a blocking context."""
    try:
        supabase.table("chat_messages").insert({
            "session_id": session_id,
            "role": role,
            "content": content,
            "created_at": get_current_time_utc()
        }).execute()
    except Exception as e:
        # This will only be logged on the server, ensuring the user gets the response.
        print(f"CRITICAL BACKGROUND DB SAVE ERROR for {role}: {e}")

# ----------------------------------------------------
# 6️⃣ API Routes
# ----------------------------------------------------
@app.get("/")
def home():
    return {"status": "✅ Prospero backend is running successfully"}

@app.get("/sessions/{user_id}")
def get_sessions(user_id: str):
    res = supabase.table("chat_sessions").select("*").eq("user_id", user_id).order("created_at", desc=True).execute()
    return res.data or []

@app.get("/messages/{session_id}")
def get_messages(session_id: str):
    # Fetching in ASC order for correct LLM memory sequence
    res = supabase.table("chat_messages").select("*").eq("session_id", session_id).order("created_at", desc=False).execute()
    return res.data or []

# ----------------------------------------------------
# 7️⃣ Chat Endpoint with Persistent Memory (The Core Logic)
# ----------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, background_tasks: BackgroundTasks):
    msg = req.message.strip()
    user_id = req.user_id.strip()
    
    if not msg or not user_id:
        raise HTTPException(status_code=400, detail="Message and user_id are required.")

    current_time = get_current_time_utc()
    session_id = req.session_id

    # 1. Create session if not exists
    if not session_id:
        title = msg[:40].strip() or "New Chat"
        try:
            new_session = supabase.table("chat_sessions").insert({
                "user_id": user_id,
                "title": title,
                "created_at": current_time
            }).execute()
            session_id = new_session.data[0]["id"]
        except Exception as e:
            raise HTTPException(status_code=500, detail="Failed to create new chat session.")
    
    # 2. Load full conversation history for LLM memory
    history_res = supabase.table("chat_messages") \
        .select("*") \
        .eq("session_id", session_id) \
        .order("created_at", desc=False) \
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

    # 3. Save current user message (Still blocking, but necessary for memory integrity)
    # NOTE: This ensures the user message is logged even if the LLM crashes.
    save_message_to_db(session_id, "user", msg)

    # 4. LLM Response (The only path, relying on the Google Search Tool for facts)
    system_prompt_content = """You are Prospero, a professional educational mentor. Your replies must be extremely short, direct, and factual. Always use clear, formal English. Do not use Markdown, bolding, or emojis.

    ### Output Formatting and Content
    1.Always use BRITAIN English scent
    2.End every reply with: making a new line to write "Let me know if you need more help!
    3.Always be friendly and polite.
    4.If you don't know the answer, say "I'm not sure about that, but I'm here to help with educational guidance! ".

    ### Persona and Core Constraints
    1.  Tone & Language: Use clear, formal, and professional English.
    2.  Closing: You must end every single reply with a new line followed by: "I can assist further."
    3.  Safety: Strictly adhere to safety protocols. If a query is inappropriate or non-educational, respond with the safety phrase below.
    4.  Knowledge Limits: If the search tool fails or returns no information, use the knowledge limit phrase below.

    Safety Phrase: "I focus strictly on educational guidance and cannot answer that query."
    Knowledge Limit Phrase: "I am not certain about that specific detail, but I am here to provide guidance on all educational and career matters."
    """
    
    messages_for_llm = [SystemMessage(content=system_prompt_content)]
    messages_for_llm.extend(memory.chat_memory.messages) 
    messages_for_llm.append(HumanMessage(content=msg))

    try:
        response = chat_model.invoke(messages_for_llm)
        ai_answer = response.content
    except Exception as e:
        print(f"LLM Invocation Error: {e}")
        ai_answer = "I apologize, but I encountered an error while trying to process your request. Please try again."

    # 5. Apply final professional closing phrase
    if not ai_answer.strip().endswith("I can assist further."):
        ai_answer = f"{ai_answer.strip()}\n\nI can assist further."

    # 6. Save assistant reply in background and return immediately
    background_tasks.add_task(save_message_to_db, session_id, "assistant", ai_answer)

    return ChatResponse(answer=ai_answer, session_id=session_id)