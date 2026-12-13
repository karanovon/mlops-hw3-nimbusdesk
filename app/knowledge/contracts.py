from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False,
    )


class SearchArguments(Contract):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True,
    )

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)


class SearchSource(Contract):
    document_id: str
    version: int = Field(gt=0)
    title: str
    scope: Literal["public", "tenant", "operator"]
    tenant_id: str | None
    source_kind: str
    chunker_version: str
    chunk_id: int = Field(ge=0)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    content: str
    score: float = Field(ge=-1.000001, le=1.000001)

    @model_validator(mode="after")
    def validate_offsets(self):
        if self.end_offset - self.start_offset != len(self.content):
            raise ValueError("Source offsets do not match content")
        return self


class SearchFilters(Contract):
    tenant_id: str
    role: Literal["user", "operator"]
    status: Literal["current"]
    chunker_version: str


class EmbeddingUsage(Contract):
    model: str
    input_tokens: int = Field(ge=0)
    duration_ms: float = Field(ge=0)
    request_id: str | None


class SearchResult(Contract):
    query: str
    index_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    filters: SearchFilters
    results: list[SearchSource] = Field(max_length=10)
    embedding_usage: EmbeddingUsage
