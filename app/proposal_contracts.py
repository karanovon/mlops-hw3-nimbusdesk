from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from domain.proposals import TicketDraft


class ProposalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    proposal_id: str = Field(
        pattern=r"^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$"
    )
    version: int = Field(gt=0)
    content: TicketDraft
    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    status: Literal["pending"]
    ticket_id: None
