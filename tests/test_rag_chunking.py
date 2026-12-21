from retainiq import rag


def test_load_chunks_splits_paragraphs_and_bullets(tmp_path, monkeypatch):
    knowledge_base = tmp_path / "knowledge_base"
    knowledge_base.mkdir()
    (knowledge_base / "RIQ-KB-003_example.md").write_text(
        "# Example title\n\n"
        "A paragraph\ncontinued on another line.\n\n"
        "- First bullet\n"
        "- Second bullet\n"
    )
    monkeypatch.setattr(rag, "KB_DIR", knowledge_base)

    chunks = rag.load_chunks()

    assert chunks == [
        {
            "source": "RIQ-KB-003_example.md",
            "doc_id": "RIQ-KB-003",
            "id": 0,
            "text": "Example title: A paragraph continued on another line.",
        },
        {
            "source": "RIQ-KB-003_example.md",
            "doc_id": "RIQ-KB-003",
            "id": 1,
            "text": "Example title: First bullet",
        },
        {
            "source": "RIQ-KB-003_example.md",
            "doc_id": "RIQ-KB-003",
            "id": 2,
            "text": "Example title: Second bullet",
        },
    ]


def test_load_chunks_can_make_one_chunk_per_document(tmp_path, monkeypatch):
    knowledge_base = tmp_path / "knowledge_base"
    knowledge_base.mkdir()
    (knowledge_base / "RIQ-KB-003_example.md").write_text(
        "# Example title\n\n"
        "A paragraph\ncontinued on another line.\n\n"
        "- First bullet\n"
        "- Second bullet\n"
    )
    monkeypatch.setattr(rag, "KB_DIR", knowledge_base)

    chunks = rag.load_chunks(by="document")

    assert chunks == [
        {
            "source": "RIQ-KB-003_example.md",
            "doc_id": "RIQ-KB-003",
            "id": 0,
            "text": (
                "Example title: A paragraph continued on another line. "
                "First bullet Second bullet"
            ),
        }
    ]
