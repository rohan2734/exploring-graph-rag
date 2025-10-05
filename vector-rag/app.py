import os

from sentence_transformers import SentenceTransformer
import pinecone
from dotenv import load_dotenv

load_dotenv()

model = SentenceTransformer('all-MiniLM-L6-v2')

pinecone_api_key=os.getenv("PINECONE_API_KEY")
# print(f"model: {model}")
pinecone.init(api_key=pinecone_api_key)
