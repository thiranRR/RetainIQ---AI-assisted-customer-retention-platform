import chromadb
from sentence_transformers import SentenceTransformer
from retainiq.rag import load_chunks

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="chroma_db")          # saves to disk
collection = client.get_or_create_collection(
    "policies", metadata={"hnsw:space": "cosine"})            # cosine distance

chunks = load_chunks()

# TODO 1: add the chunks. collection.add() takes four lists of the same length:
texts = [chunk["text"] for chunk in chunks]
ids = [f"chunnk-{chunk['id']}" for chunk in chunks]
metadatas = [{"source": chunk["source"]} for chunk in chunks]
embeddings = model.encode(texts).tolist()
collection.upsert(
    ids=ids,
    metadatas=metadatas,
    documents=texts,
    embeddings=embeddings,   
)

questions = [
    "Who can approve a $10 loyalty credit?",
    "Which staff member can sign off on a small bill discount?",
    "How old must a phone be to get an upgrade deal?",
]

for question in questions:
    print("\nQUESTION:", question)
    q = model.encode([question]).tolist()
    res = collection.query(query_embeddings=q, n_results=3)

    for document, metadata, distance in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        similarity = 1 - distance
        print(f"  {similarity:.3f}  {metadata['source']} | {document}")
