import json
from pathlib import Path

import pytest

from app.knowledge.chunking import chunker_version, split_text


def test_short_document_is_preserved_exactly():
    text = "  Лимит Team — 1024 МиБ. Граница включается.  "
    chunks = split_text(text)

    assert len(chunks) == 1
    assert chunks[0].content == text
    assert chunks[0].start_offset == 0
    assert chunks[0].end_offset == len(text)


def test_long_document_offsets_and_overlap():
    text = "Документ с Unicode: ё, 漢, 🙂. " * 100
    size, overlap = 100, 20
    chunks = split_text(text, size=size, overlap=overlap)

    assert len(chunks) > 1
    assert [chunk.chunk_id for chunk in chunks] == list(range(len(chunks)))

    for chunk in chunks:
        assert chunk.content == text[chunk.start_offset:chunk.end_offset]
        assert len(chunk.content) <= size

    for previous, current in zip(chunks, chunks[1:]):
        assert current.start_offset == previous.end_offset - overlap

    reconstructed = chunks[0].content + "".join(
        chunk.content[overlap:] for chunk in chunks[1:]
    )
    assert reconstructed == text


@pytest.mark.parametrize("size,overlap", [
    (0, 0),
    (100, -1),
    (100, 100),
    (100, 101),
])
def test_invalid_chunking_parameters(size, overlap):
    with pytest.raises(ValueError):
        split_text("Документ", size=size, overlap=overlap)


@pytest.mark.parametrize("text", ["", "   \n\t"])
def test_empty_text_has_no_chunks(text):
    assert split_text(text) == []


def test_supplied_corpus_fits_without_truncation():
    path = Path(__file__).resolve().parents[1] / "data/knowledge.jsonl"
    documents = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(documents) == 27
    assert chunker_version() == "chars-v1-size800-overlap100"

    for document in documents:
        chunks = split_text(document["text"])
        assert len(chunks) == 1
        assert chunks[0].content == document["text"]
