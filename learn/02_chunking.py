from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np

KB_DIR = Path("knowledge_base")


def load_chunks():
    chunks = []
    for path in sorted(KB_DIR.glob("*.md")):
        if path.name == "README.md":
            continue
        lines = path.read_text().splitlines()

        # TODO 1: find the title
        title = ""
        for line in lines:
            if line.startswith("# "):                      # hint: line.startswith("# ")
                title = line[2:]              # hint: slice off the first 2 characters, line[2:]
                break

        # TODO 2 and 3: one chunk per bullet
        for line in lines:
            if line.startswith("- "):                      # hint: line.startswith("- ")
                text = title + ": " + line[2:]               # hint: title + ": " + the bullet without "- "
                chunks.append({"source": path.name, "id": len(chunks), "text": text})
    return chunks

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

if __name__ == "__main__":
    chunks = load_chunks()
    print(len(chunks), "chunks")
    for c in chunks:
        print(c["id"], c["source"], "|", c["text"])
    # TODO 4: embed all chunk texts with the model from Step 1
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]
    vecs = model.encode(texts)
    # TODO 5: for each question below, print the TOP 3 chunks with score and source
    questions = [
        "Who can approve a $10 loyalty credit?",
        "Which staff member can sign off on a small bill discount?",
        "How old must a phone be to get an upgrade deal?",
    ]
    for question in questions:
        print("\nQUESTION:", question)
        q = model.encode([question])[0]
        scores = [(cosine(q, v), c) for c, v in zip(chunks, vecs)]
        for score, c in sorted(scores, key=lambda x: x[0], reverse=True)[:3]:
            print(f"  {score:.3f}  {c['source']} | {c['text']}")