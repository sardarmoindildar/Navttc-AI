import os
import time
import base64
import re
import json
import asyncio
import edge_tts
from groq import Groq
import google.generativeai as genai
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# 🌟 MACHINE LEARNING LIBRARIES 🌟
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

os.makedirs("data", exist_ok=True)
os.makedirs("static", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")

# ==========================================
# 🌟 API SETUPS 🌟
# ==========================================
# GROQ API (Sirf Mic/Whisper ke liye)
GROQ_API_KEY = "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"
try:
    groq_client = Groq(api_key=GROQ_API_KEY)
except:
    groq_client = None

# GEMINI API (Chat aur Details ke liye)
GEMINI_API_KEY = "AIzaSyAy6rRv9z3aHShxlIDBBBdhIUuR7DXpql0" 
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel('gemini-1.5-flash')

# ==========================================
# 📂 DATA FORMATTER 📂
# ==========================================
def load_full_text_data():
    full_text = ""
    filenames = {
        "final_receptionist_training_data.json": "OGDCL CSR PROGRAMS",
        "pymdp_regualr_program.json": "PMYDP REGULAR PROGRAMS",
        "takamol_data.json": "TAKAMOL PROGRAM"
    }
    chunks = []
    for file, title in filenames.items():
        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
                chunk = f"{title} FULL DETAILS:\n{json.dumps(data, ensure_ascii=False)}"
                chunks.append(chunk)
        except: pass
    return chunks

knowledge_base = load_full_text_data()

# ==========================================
# 🧠 RAG SYSTEM (FAISS) 🧠
# ==========================================
try:
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = embedding_model.encode(knowledge_base)
    dimension = embeddings.shape[1]
    vector_db = faiss.IndexFlatL2(dimension)
    vector_db.add(embeddings)
    rag_enabled = True
except Exception as e:
    rag_enabled = False
    print("RAG Error:", e)

@app.get("/")
async def serve_frontend():
    file_path = os.path.join("static", "index.html")
    if os.path.exists(file_path): return FileResponse(file_path)
    return HTMLResponse("<h1>Error: static/index.html not found!</h1>", status_code=404)

# ==========================================
# 🧠 MEMORY SYSTEM 🧠
# ==========================================
HISTORY_FILE = os.path.join("data", "chat_history.json")

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f: return json.load(f)
        except: return []
    return []

def save_history(history):
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except: pass

CHAT_HISTORY = load_history()

@app.get("/api/get_history")
async def get_chat_history():
    return JSONResponse({"history": CHAT_HISTORY})

async def get_response_text(query: str, lang: str) -> str:
    global CHAT_HISTORY
    is_ur = (lang == "Urdu")
    target_lang = "URDU (Nastaliq script)" if is_ur else "ENGLISH"
    
    q_lower = query.lower().strip()
    if q_lower in ["aslamukum", "salam", "assalam o alaikum", "aoa"]:
        return "وعلیکم السلام! میں نیوٹیک ریسیپشنسٹ ہوں، میں آپ کی کیا مدد کر سکتا ہوں؟" if is_ur else "Walaikum Assalam! I am the NAVTTC receptionist, how can I help you?"

    if any(word in q_lower for word in ["admission", "apply", "contact", "phone"]):
        if is_ur: return "### داخلہ اور رابطہ کی معلومات\n- **آن لائن اپلائی کریں:** https://nsis.navttc.gov.pk/sign-in\n- **فون نمبر:** 051-111-628-882"
        return "### Admission Info\n- **Apply:** https://nsis.navttc.gov.pk/sign-in\n- **Phone:** 051-111-628-882"

    try:
        loop = asyncio.get_running_loop()
        
        if rag_enabled:
            query_vector = embedding_model.encode([query])
            _, indices = vector_db.search(query_vector, k=1)
            context_data = knowledge_base[indices[0][0]]
        else:
            context_data = "Data unavailable."

        def fetch_gemini():
            prompt = f"""You are the official NAVTTC Receptionist AI at Islamabad Centre.
            STRICT RULE: Reply ONLY in {target_lang}. Use proper headings and bullet points. Give COMPLETE detail.
            If asked something outside NAVTTC, say: "I can only help with NAVTTC information."
            
            [CONTEXT]
            {context_data}

            [HISTORY]
            {json.dumps(CHAT_HISTORY[-6:], ensure_ascii=False)}

            User Query: {query}
            Response:"""
            response = gemini_model.generate_content(prompt)
            return response.text

        bot_reply = await loop.run_in_executor(None, fetch_gemini)
        bot_reply = bot_reply.replace("*", "")

        # 🚀 EXACT BUG FIX: Ab "Takamol" ya "Program" ka "am" Subah nahi banega! 🚀
        if is_ur:
            time_fixes = {
                r"\bMonday\b": "پیر", r"\bTuesday\b": "منگل", r"\bWednesday\b": "بدھ",
                r"\bThursday\b": "جمعرات", r"\bFriday\b": "جمعہ", r"\bSaturday\b": "ہفتہ", r"\bSunday\b": "اتوار",
                r"\b12:00 PM\b": "دوپہر 12 بجے", r"\b12:30 PM\b": "دوپہر ساڑھے 12 بجے",
                r"\b1:00 PM\b": "دوپہر 1 بجے", r"\b1:30 PM\b": "دوپہر ڈیڑھ بجے",
                r"\b2:00 PM\b": "دوپہر 2 بجے", r"\b2:30 PM\b": "دوپہر ڈھائی بجے",
                r"\b3:00 PM\b": "سہ پہر 3 بجے", r"\b3:30 PM\b": "سہ پہر ساڑھے 3 بجے",
                r"\b4:00 PM\b": "شام 4 بجے", r"\b4:30 PM\b": "شام ساڑھے 4 بجے",
                r"\b5:00 PM\b": "شام 5 بجے",
                r"\b12:00\b": "12 بجے", r"\b13:00\b": "1 بجے", r"\b14:00\b": "2 بجے", 
                r"\b15:00\b": "3 بجے", r"\b16:00\b": "4 بجے", r"\b17:00\b": "5 بجے",
                r"\bAM\b": "صبح", r"\bPM\b": "بجے"
            }
            for eng_pattern, urd in time_fixes.items(): 
                bot_reply = re.sub(f"(?i){eng_pattern}", urd, bot_reply)

        CHAT_HISTORY.append({"role": "user", "content": query})
        CHAT_HISTORY.append({"role": "assistant", "content": bot_reply})
        save_history(CHAT_HISTORY)
        return bot_reply

    except Exception as e:
        return "سرور میں کچھ مسئلہ ہے، براہ کرم دوبارہ کوشش کریں۔" if is_ur else "Server error, please try again."

async def generate_tts(text: str, lang_code: str) -> str:
    try:
        clean_text = text.replace("#", "").replace("*", "")
        clean_text = re.sub(r'http\S+', 'لنک' if lang_code == "ur" else 'link', clean_text)
        
        if lang_code == "ur":
            replace_map = {"PMYDP": "پی ایم وائی ڈی پی", "OGDCL": "او جی ڈی سی ایل", "E-Commerce": "ای کامرس", "AI": "اے آئی", "USD": "ڈالر"}
            for k, v in replace_map.items(): clean_text = re.sub(rf"(?i)\b{k}\b", v, clean_text)
            voice = "ur-PK-AsadNeural"
        else:
            voice = "en-US-AriaNeural"
            
        communicate = edge_tts.Communicate(clean_text, voice)
        temp_file = os.path.join("data", f"voice_{int(time.time())}.mp3")
        await communicate.save(temp_file)
        with open(temp_file, "rb") as f: b64 = base64.b64encode(f.read()).decode('utf-8')
        os.remove(temp_file)
        return b64
    except: return ""

@app.post("/api/process_audio")
async def process_audio(lang: str = Form("English"), audio: UploadFile = File(None), text: str = Form(None)):
    user_text = text if text else ""
    if audio:
        contents = await audio.read()
        def transcribe():
            return groq_client.audio.transcriptions.create(file=("audio.webm", contents), model="whisper-large-v3")
        try:
            res = await asyncio.get_running_loop().run_in_executor(None, transcribe)
            user_text = res.text
            if "thank you" in user_text.lower() and len(user_text) < 15: user_text = ""
        except: user_text = ""

    if not user_text:
        msg = "معذرت، آواز نہیں آئی۔" if lang == "Urdu" else "Sorry, I couldn't hear you."
        return JSONResponse({"user_text": "", "response_text": msg, "audio_b64": await generate_tts(msg, "ur" if lang == "Urdu" else "en")})

    bot_ans = await get_response_text(user_text, lang)
    audio_b64 = await generate_tts(bot_ans, "ur" if lang == "Urdu" else "en")
    return JSONResponse({"user_text": user_text, "response_text": bot_ans, "audio_b64": audio_b64})