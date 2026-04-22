import sys
sys.path.insert(0, '.')
from app.services.vector_service import vector_service
import chromadb
from chromadb.config import Settings

print("Checking ChromaDB...")
client = chromadb.HttpClient(host="localhost", port=8001)
print("Collections:", client.list_collections())
for col in client.list_collections():
    print(f"Collection: {col.name}, count: {col.count()}")
    # get some items
    try:
        results = col.peek()
        print(f"  sample ids: {results['ids'][:3] if results['ids'] else 'none'}")
    except Exception as e:
        print(f"  error: {e}")