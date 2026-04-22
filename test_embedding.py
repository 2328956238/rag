import sys
sys.path.insert(0, '.')
from app.services.vector_service import vector_service
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# 尝试嵌入一个查询
try:
    print("Testing embedding...")
    embedding = vector_service.embeddings.embed_query("test")
    print(f"Embedding dimension: {len(embedding)}")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()