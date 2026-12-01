from pydantic import BaseModel, Field


class CVText(BaseModel):
    """Text extracted from the uploaded CV, for the user to review before POST /profile."""

    text: str = Field(description="The CV's plain text, cleaned up; nothing is stored")
