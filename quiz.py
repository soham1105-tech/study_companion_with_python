import sqlite3
import json
from groq import Groq
from rag import retrieve_context
from config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)

# ─── Database Setup ───────────────────────────────────────────
def init_db():
    conn = sqlite3.connect("scores.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS scores (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject TEXT,
        topic TEXT,
        score INTEGER,
        total INTEGER,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    conn.commit()
    conn.close()

def save_score(subject, topic, score, total):
    conn = sqlite3.connect("scores.db")
    c = conn.cursor()
    c.execute("INSERT INTO scores (subject, topic, score, total) VALUES (?, ?, ?, ?)",
              (subject, topic, score, total))
    conn.commit()
    conn.close()

def get_scores():
    conn = sqlite3.connect("scores.db")
    c = conn.cursor()
    c.execute("SELECT subject, topic, score, total, timestamp FROM scores ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    return rows

# ─── Quiz Generation ──────────────────────────────────────────
def generate_quiz(subject, topic, num_questions=5):
    context = retrieve_context(f"{topic} {subject}", subject_name=subject)
    
    prompt = f"""Generate {num_questions} multiple choice questions about "{topic}" in {subject}.

{"Use this context from the student's notes: " + context if context else "Use your knowledge."}

Return ONLY a valid JSON array, no extra text, no markdown, no backticks. Format:
[
  {{
    "question": "question text here",
    "options": ["A. option1", "B. option2", "C. option3", "D. option4"],
    "answer": "A",
    "explanation": "brief explanation"
  }}
]"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a MAKAUT CSE exam question generator. Return only valid JSON."},
            {"role": "user", "content": prompt}
        ]
    )
    
    raw = response.choices[0].message.content.strip()
    
    # Clean up if model adds backticks anyway
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()
    
    try:
        questions = json.loads(raw)
        return questions
    except json.JSONDecodeError:
        return []