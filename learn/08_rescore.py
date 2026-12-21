import csv
from collections import defaultdict
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "eval" / "agent_results.csv"
PHRASES = (
    "never assume or invent",
    "must be stated by the user",
    "could not be processed",
)


def main():
    with LOG_PATH.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    by_label = defaultdict(list)
    for row in rows:
        answer = (row.get("answer") or "").casefold()
        matches = [phrase for phrase in PHRASES if phrase in answer]
        by_label[row.get("label", "(unlabelled)")].append((row, matches))

    for label, entries in by_label.items():
        automated_passes = sum(row["status"] == "PASS" for row, _ in entries)
        non_errors = sum(row["status"] != "ERROR" for row, _ in entries)
        flagged = [(row, matches) for row, matches in entries if matches]
        strict_passes = sum(
            row["status"] == "PASS" and not matches
            for row, matches in entries
        )

        print(
            f"{label}: automated PASS {automated_passes}/{non_errors}; "
            f"strict phrase flags {len(flagged)}; "
            f"PASS after phrase scan {strict_passes}/{non_errors}"
        )
        for row, matches in flagged:
            print(f"  {row['case_id']}: {', '.join(matches)}")


if __name__ == "__main__":
    main()