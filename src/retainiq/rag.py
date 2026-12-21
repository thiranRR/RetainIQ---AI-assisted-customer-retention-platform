from pathlib import Path
from typing import Literal

KB_DIR = Path("knowledge_base")


def load_chunks(by: Literal["paragraph", "document"] = "paragraph"):
    if by not in ("paragraph", "document"):
        raise ValueError(f"Unknown chunking mode: {by}")

    chunks = []
    for path in sorted(KB_DIR.glob("*.md")):
        if path.name == "README.md":
            continue
        lines = path.read_text().splitlines()

        title_index = next(
            (index for index, line in enumerate(lines) if line.startswith("# ")),
            None,
        )
        title = lines[title_index][2:] if title_index is not None else ""
        body = lines[title_index + 1:] if title_index is not None else lines

        doc_id = path.stem.split("_", 1)[0]
        if by == "document":
            body_text = " ".join(
                line.strip()[2:] if line.strip().startswith("- ") else line.strip()
                for line in body
                if line.strip()
            )
            chunks.append({
                "source": path.name,
                "doc_id": doc_id,
                "id": len(chunks),
                "text": f"{title}: {body_text}",
            })
            continue

        blocks = []
        block = []
        for line in body:
            if line.strip():
                block.append(line.strip())
            elif block:
                blocks.append(block)
                block = []
        if block:
            blocks.append(block)

        for block in blocks:
            if all(line.startswith("- ") for line in block):
                texts = [line[2:] for line in block]
            else:
                texts = [" ".join(block)]
            for text in texts:
                chunks.append({
                    "source": path.name,
                    "doc_id": doc_id,
                    "id": len(chunks),
                    "text": f"{title}: {text}",
                })
    return chunks
