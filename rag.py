import pdfplumber
import chromadb
from sentence_transformers import SentenceTransformer

# Initialize
embedder = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.PersistentClient(path="./study_db")

def get_or_create_collection(name="notes"):
    try:
        return chroma_client.get_collection(name)
    except:
        return chroma_client.create_collection(name)

def load_pdf(file):
    """Extract text from uploaded PDF"""
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

def chunk_text(text, chunk_size=400, overlap=50):
    """Split text into overlapping chunks"""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks

def store_notes(file, subject_name):
    collection = get_or_create_collection()
    
    text = load_pdf(file)
    
    # Debug — show how much text was extracted
    print(f"Extracted text length: {len(text)}")
    print(f"First 200 chars: {text[:200]}")
    
    if not text.strip():
        return 0  # PDF is image-based, can't extract text
    
    chunks = chunk_text(text)
    
    if not chunks:
        return 0
    
    embeddings = embedder.encode(chunks).tolist()
    ids = [f"{subject_name}_{i}" for i in range(len(chunks))]
    
    try:
        collection.delete(where={"subject": subject_name})
    except:
        pass
    
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=[{"subject": subject_name} for _ in chunks]
    )
    return len(chunks)

def retrieve_context(query, subject_name=None, top_k=3):
    """Find most relevant chunks for a query"""
    collection = get_or_create_collection()
    query_embedding = embedder.encode([query]).tolist()
    
    where_filter = {"subject": subject_name} if subject_name else None
    
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where_filter if where_filter else None
    )
    
    if results["documents"][0]:
        return "\n\n".join(results["documents"][0])
    return ""