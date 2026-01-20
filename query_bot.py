import os
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# --- 1. Import the correct LOCAL libraries ---
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama

# --- Configuration ---
DB_FAISS_PATH = "faiss_index"

# --- Caching ---

@st.cache_resource
def load_embeddings():
    print("Loading HUGGING FACE embeddings...")
    # --- 2. Use the SAME embeddings you used for indexing ---
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource
def load_vector_store(_embeddings):
    print("Loading vector store...")
    if not os.path.exists(DB_FAISS_PATH):
        st.error(f"Vector store not found at {DB_FAISS_PATH}. Please run 'indexing.py' first.")
        return None
    # We add allow_dangerous_deserialization=True because HuggingFace/FAISS requires it
    return FAISS.load_local(DB_FAISS_PATH, _embeddings, allow_dangerous_deserialization=True)

@st.cache_resource
def load_llm():
    print("Loading LOCAL LLM (Ollama)...")
    # --- 3. Use the free, local Ollama LLM ---
    # This assumes Ollama is running and you have the 'llama3' model
    # (Run 'ollama run llama3' in your terminal if not)
    return ChatOllama(model="llama3", temperature=0.1)

@st.cache_resource
def load_qa_chain(_llm, _retriever):
    print("Loading RAG chain...")
    return RetrievalQA.from_chain_type(
        llm=_llm,
        chain_type="stuff",
        retriever=_retriever,
        return_source_documents=True
    )

# --- Main Application ---
st.set_page_config(page_title="AI-Web-Knowledge-Bot", page_icon="🤖")
st.title("🤖 Internal Knowledge Bot")
st.write("Ask me anything about our case studies, projects, and tech stacks.")

# Load all components
embeddings = load_embeddings()
db = load_vector_store(embeddings)
llm = load_llm()

if db and llm:
    retriever = db.as_retriever(search_kwargs={'k': 3})
    qa_chain = load_qa_chain(llm, retriever)

    # User input
    query = st.text_input("**Your Question:**")

    if query:
        with st.spinner("Searching for answers... (This may take a moment with a local LLM)"):
            try:
                result = qa_chain.invoke({"query": query})
                
                st.subheader("Answer:")
                st.write(result["result"])
                
                st.subheader("Sources Used:")
                for doc in result["source_documents"]:
                    # Try to get a clean file name
                    source_name = os.path.basename(doc.metadata.get('source', 'Unknown'))
                    st.markdown(f"- `{source_name}`")

            except Exception as e:
                st.error(f"An error occurred: {e}")
else:
    st.warning("Bot is not ready. Please check configuration.")

