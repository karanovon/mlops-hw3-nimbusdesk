from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    start_offset: int
    end_offset: int
    content: str


def chunker_version(size=800, overlap=100):
    return f"chars-v1-size{size}-overlap{overlap}"


def split_text(text: str, size=800, overlap=100) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")

    if not text.strip():
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(
            Chunk(
                chunk_id=len(chunks),
                start_offset=start,
                end_offset=end,
                content=text[start:end],
            )
        )
        if end == len(text):
            break
        start = end - overlap

    return chunks
