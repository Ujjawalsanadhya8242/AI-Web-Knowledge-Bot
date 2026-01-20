import logging
import os
import streamlit as st
from dotenv import load_dotenv

import sqlite3
from datetime import datetime

from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.docstore.document import Document

DB_FAISS_PATH = "faiss_index"
MEMORY_DB = "memory.db"

load_dotenv()
logging.basicConfig(
    level=logging.INFO,                     # change to DEBUG for even more details
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("bot.log"),     # logs saved to file
        logging.StreamHandler()             # logs printed to terminal
    ]
)

logger = logging.getLogger(__name__)


# ---------------- MEMORY FUNCTIONS ---------------- #

def init_memory_db():
    conn = sqlite3.connect(MEMORY_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT,
            content TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    return conn

def save_memory(conn, role, content):
    conn.execute(
        "INSERT INTO memory (role, content, timestamp) VALUES (?, ?, ?)",
        (role, content, datetime.now())
    )
    conn.commit()

def fetch_recent_context(conn, limit=3):
    cursor = conn.execute(
        "SELECT role, content FROM memory ORDER BY id DESC LIMIT ?", (limit,)
    )
    rows = cursor.fetchall()
    rows.reverse()
    return "\n".join([f"{role}: {content}" for role, content in rows])

# ---------------- RAG SETUP ---------------- #

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource
def load_vectorstore(_embeddings):
    if not os.path.exists(DB_FAISS_PATH):
        st.error("No FAISS index found. Run indexing first.")
        return None
    return FAISS.load_local(DB_FAISS_PATH, _embeddings, allow_dangerous_deserialization=True)

@st.cache_resource
def load_llm():
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY missing in .env")
        return None
    return ChatGoogleGenerativeAI(model="models/gemini-2.5-pro", temperature=0.1)

# ✅ FIXED: prefix argument with _ so Streamlit won't try to hash
@st.cache_resource
def build_chain(_llm):
    prompt = PromptTemplate(
        input_variables=["chat_history", "context", "query"],
        template="""
You are Organization's internal AI assistant. 
Answer naturally, concisely, and conversationally.

Conversation history:
{chat_history}

Relevant Company Documents:
{context}

User Question:
{query}

If unsure, say you don't know instead of guessing.

Final Answer:
"""

    )
    return LLMChain(llm=_llm, prompt=prompt)

# ---------------- STREAMLIT UI ---------------- #

st.set_page_config(page_title="AI-Web-Knowledge-Bot", page_icon="🤖")
st.title("🤖 Internal Knowledge Bot")
st.write("Ask anything about our projects, clients, employees, tech stacks. Memory + RAG enabled!")

embeddings = load_embeddings()
db = load_vectorstore(embeddings)
llm = load_llm()

if db and llm:
    retriever = db.as_retriever(search_kwargs={"k": 3})
    
    # ✅ Build chain works now without error
    chain = build_chain(llm)

    conn = init_memory_db()
    query = st.text_input("Your question:")
    

    if query:
        logger.info(f"User query received: {query}")
        with st.spinner("Thinking..."):

            # Save user message
            save_memory(conn, "user", query)

            # Get chat history
            chat_history = fetch_recent_context(conn)

            # Retrieve docs
            docs = retriever.get_relevant_documents(query)
            context = "\n\n".join(d.page_content for d in docs)
            logger.info("Searching vector store for relevant docs...")
            docs = retriever.get_relevant_documents(query)
            logger.info(f"Retrieved {len(docs)} documents.")

            logger.info("Sending prompt to LLM...")
            # Ask LLM
            answer = chain.run(chat_history=chat_history, context=context, query=query)

            # Save assistant reply
            save_memory(conn, "assistant", answer)

            st.subheader("Answer:")
            st.write(answer)
            logger.info("LLM response received successfully.")

            st.subheader("Sources:")
            # Show unique sources
            sources = list({os.path.basename(d.metadata.get("source", "Unknown")) for d in docs})
            for s in sources:
                st.write("•", s)

