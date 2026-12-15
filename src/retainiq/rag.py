from pathlib import Path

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