# import os
# from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
# from langchain_community.vectorstores import FAISS
# #from langchain_openai import OpenAIEmbeddings
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from dotenv import load_dotenv
# from langchain_huggingface import HuggingFaceEmbeddings

# load_dotenv()
# # 1. Set your OpenAI API Key
# # (It's better to set this as an environment variable)

# os.environ["GOOGLE_API_KEY"] = "AIzaSyAiahfNweBWprFW7HUp2GDCXAoZQya927c" 

# DATA_PATH = "content_doc"
# DB_FAISS_PATH = "faiss_index"

# def create_vector_db():
#     print("Loading documents...")
#     # Use DirectoryLoader, which can handle multiple file types
#     # For .docx and .pptx, 'unstructured' will be used
#     # For .pdf, we specify PyPDFLoader
#     loader = DirectoryLoader(
#     DATA_PATH,
#     glob="**/*.pdf",
#     loader_cls=PyPDFLoader  # <-- This is the correct argument
# )
    
#     documents = loader.load()
#     if not documents:
#         print("No documents found. Please add documents to the 'content_knowledge' folder.")
#         return

#     print(f"Loaded {len(documents)} documents.")

#     print("Splitting documents into chunks...")
#     # 2. Split documents into smaller chunks
#     text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
#     texts = text_splitter.split_documents(documents)
#     print(f"Split into {len(texts)} chunks.")

#     print("Creating embeddings and vector store...")
#     # 3. Create embeddings (converts text to numbers)
#     embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

#     # 4. Create vector store and save it
#     db = FAISS.from_documents(texts, embeddings)
#     db.save_local(DB_FAISS_PATH)
#     print(f"--- Vector store created and saved at {DB_FAISS_PATH} ---")


# if __name__ == "__main__":
#     create_vector_db()



import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
# Use the same local embeddings as the bot
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Make sure these paths are correct ---
# This MUST be the folder containing your PDFs
DATA_PATH = "/home/dtp2025/Documents/imp/lang_project/content_doc" 
DB_FAISS_PATH = "faiss_index"

def create_vector_db():
    print(f"Loading documents from {DATA_PATH}...")
    
    # Use DirectoryLoader to load all PDFs from the folder
    loader = DirectoryLoader(
        DATA_PATH,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader, # Use PyPDFLoader for all PDF files
        show_progress=True, # Show a progress bar
        use_multithreading=True # Speed up loading
    )
    
    documents = loader.load()
    if not documents:
        print(f"No documents found in {DATA_PATH}. Please check the path.")
        return

    print(f"Loaded {len(documents)} documents.")

    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    print(f"Split into {len(texts)} chunks.")

    print("Creating embeddings and vector store... (This will take a few minutes)")
    # Use the same local embeddings as the query bot
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2") 

    # Create vector store and save it
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    print(f"--- Vector store created and saved at {DB_FAISS_PATH} ---")


if __name__ == "__main__":
    # Safety check: ensure the data path exists
    if not os.path.exists(DATA_PATH) or not os.path.isdir(DATA_PATH):
        print(f"Error: DATA_PATH '{DATA_PATH}' does not exist or is not a directory.")
    else:
        create_vector_db()