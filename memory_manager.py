import sqlite3
from datetime import datetime

def init_memory_db():
    conn = sqlite3.connect("memory.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            user_input TEXT,
            bot_response TEXT
        )
    """)
    conn.commit()
    return conn

def save_interaction(conn, user_input, bot_response):
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO sessions (timestamp, user_input, bot_response) VALUES (?, ?, ?)",
        (datetime.now().isoformat(), user_input, bot_response)
    )
    conn.commit()

def fetch_recent_sessions(conn, limit=5):
    cursor = conn.cursor()
    cursor.execute("SELECT id, timestamp FROM sessions ORDER BY id DESC LIMIT ?", (limit,))
    return cursor.fetchall()

def fetch_session(conn, session_id):
    cursor = conn.cursor()
    cursor.execute("SELECT user_input, bot_response FROM sessions WHERE id=?", (session_id,))
    return cursor.fetchall()

def generate_final_summary(conn, llm):
    cursor = conn.cursor()
    cursor.execute("SELECT user_input, bot_response FROM sessions ORDER BY id DESC LIMIT 10")
    rows = cursor.fetchall()
    if not rows:
        return
    conversation_text = "\n".join([f"User: {r[0]}\nBot: {r[1]}" for r in rows])
    summary = llm.invoke(f"Summarize this recent conversation:\n{conversation_text}")
    with open("session_summary.txt", "w") as f:
        f.write(summary)

# memory_manager.py
import sqlite3

def init_memory_db():
    conn = sqlite3.connect("memory.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT,
            content TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    return conn

def save_memory(conn, role, content):
    cursor = conn.cursor()
    cursor.execute("INSERT INTO memory (role, content) VALUES (?, ?)", (role, content))
    conn.commit()

def fetch_recent_context(conn, limit=3):
    cursor = conn.cursor()
    cursor.execute("SELECT role, content FROM memory ORDER BY timestamp DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    return [{"role": r[0], "content": r[1]} for r in rows]
