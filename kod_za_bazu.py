import chromadb
from sentence_transformers import SentenceTransformer   
import json 

# učitaj embedding model
model = SentenceTransformer("all-MiniLM-L6-v2") 

# učitaj JSON
with open("fesb_faq.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# spoji se na ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection( 
    name="fesb_faq"
)

documents = []
metadatas = []
ids = []

for i, item in enumerate(data):
    # tekst koji embedding model vidi
    text = f"Pitanje: {item['pitanje']}\nOdgovor: {item['odgovor']}"
    documents.append(text)
    metadatas.append(item["metadata"])
    ids.append(str(i))

# generiraj embeddinge
embeddings = model.encode(documents).tolist()

# spremi u bazu
collection.add(
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas,
    ids=ids
)

print("Vektorska baza kreirana!")