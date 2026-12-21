import csv, time
from retainiq.rag_pipeline import retrieve, answer, REFUSAL
import argparse, datetime, os
from retainiq import rag_pipeline as rp 
from google.genai import errors

parser = argparse.ArgumentParser()
parser.add_argument("--label", default="unlabelled")
parser.add_argument("--questions", default="eval/rag_questions.csv")
args = parser.parse_args()

with open(args.questions, encoding="utf-8", newline="") as questions_file:
    rows = [r for r in csv.DictReader(questions_file) if r.get("question_id")]

answerable_total = hit1 = hit3 = hit5 = 0
keyword_scores = []
unanswerable_total = correct_refusals = 0
false_refusals = 0
failed_rows = []
error_rows = []

for r in rows:
    answerable = r["is_answerable"] == "true"
    expected_ids = set((r.get("expected_source_ids") or "").split(";"))
    raw = retrieve(r["question"], k=5, min_similarity=-1)   # raw top 5, no cutoff
    try:
        text, _ = answer(r["question"])
    except errors.ServerError as exc:
        print("ERROR on", r["question_id"], type(exc).__name__)
        error_rows.append(r["question_id"])
        continue

    if answerable:
        answerable_total += 1
        false_refusals += text.startswith(REFUSAL)
        hit_at_1 = bool(raw) and raw[0]["doc_id"] in expected_ids
        hit_at_3 = any(chunk["doc_id"] in expected_ids for chunk in raw[:3])
        hit_at_5 = any(chunk["doc_id"] in expected_ids for chunk in raw)
        hit1 += hit_at_1
        hit3 += hit_at_3
        hit5 += hit_at_5

        keywords = [
            keyword.strip().lower()
            for keyword in r["expected_keywords"].split(";")
            if keyword.strip()
        ]
        keyword_score = (
            sum(keyword in text.lower() for keyword in keywords) / len(keywords)
            if keywords else 0
        )
        keyword_scores.append(keyword_score)

        reasons = []
        if text.startswith(REFUSAL):
            reasons.append("false refusal")
        if not hit_at_3:
            reasons.append("expected source not in top 3")
        if keyword_score < 1:
            reasons.append(f"keyword score {keyword_score:.0%}")
        if reasons:
            failed_rows.append((r["question_id"], r["question"], ", ".join(reasons), text))
    else:
        unanswerable_total += 1
        correct_refusal = text.startswith(REFUSAL)
        correct_refusals += correct_refusal
        if not correct_refusal:
            failed_rows.append((
                r["question_id"], r["question"], "missing required refusal", text
            ))

    time.sleep(4)

def show_rate(label, successes, total):
    rate = f"{successes / total:.1%}" if total else "n/a"
    print(f"{label}: {successes}/{total} ({rate})")

show_rate("Hit@1", hit1, answerable_total)
show_rate("Hit@3", hit3, answerable_total)
show_rate("Hit@5", hit5, answerable_total)
mean_score = sum(keyword_scores) / len(keyword_scores) if keyword_scores else 0
print(f"Mean keyword score: {mean_score:.1%}")
show_rate("Refusal accuracy", correct_refusals, unanswerable_total)
print(f"False refusals: {false_refusals}/{answerable_total}")

print("\nFailed rows:")
for question_id, question, reason, text in failed_rows:
    print(f"\n{question_id}: {question}\n  Reason: {reason}\n  Answer: {text}")

row = {
    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    "run_label": args.label,
    "collection": rp.COLLECTION_NAME,
    "answer_k": rp.ANSWER_K,
    "temperature": rp.TEMPERATURE,
    "prompt_version": rp.PROMPT_VERSION,
    "hit1": f"{hit1}/{answerable_total}",
    "hit3": f"{hit3}/{answerable_total}",
    "hit5": f"{hit5}/{answerable_total}",
    "keyword": f"{mean_score:.3f}",
    "refusal_acc": f"{correct_refusals}/{unanswerable_total}",
    "false_refusals": f"{false_refusals}/{answerable_total}",
    "errored_rows": len(error_rows),
}

path = "eval/results.csv"
new_file = not os.path.exists(path)
with open(path, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=row.keys())
    if new_file:
        writer.writeheader()               # header only the first time
    writer.writerow(row)
print("Logged to", path)