from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

# The "documents" we search through
sentences = [
    "Credits up to $10 may be approved by a retention executive.",
    "A team leader must approve handset offers.",
    "Handset offers apply to phones older than 300 days.",
    "The weather is sunny today.",
]
vecs = model.encode(sentences)

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# The questions we try. Add your own here.
questions = [
    "Who can approve a $10 loyalty credit?",
    "Which staff member can sign off on a small bill discount?",
    "How old must a phone be to get an upgrade deal?",
]

for question in questions:
    print("\nQUESTION:", question)
    q = model.encode([question])[0]
    scores = [(cosine(q, v), s) for s, v in zip(sentences, vecs)]
    for score, s in sorted(scores, reverse=True):
        print(f"  {score:.3f}  {s}")