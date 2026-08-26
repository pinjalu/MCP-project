"""Pydantic models for the project management layer."""

from datetime import datetime

from pydantic import BaseModel, Field

from mcp_project.core.time_utils import IST


class Project(BaseModel):
    """A single codebase registered with this MCP server."""

    project_id: str = Field(
        ...,
        description="Stable, unique identifier used to reference this project in tool calls.",
    )
    name: str = Field(
        ...,
        description="Human-readable name, derived from the directory name.",
    )
    path: str = Field(
        ...,
        description="Absolute, normalized filesystem path to the project root.",
    )
    registered_at: datetime = Field(
        default_factory=lambda: datetime.now(IST),
        description="IST timestamp when the project was registered.",
    )


class ProjectProfile(BaseModel):
    """What a project 'is', inferred from marker files (static discovery only)."""

    project_id: str = Field(..., description="The project this profile describes.")
    languages: list[str] = Field(default_factory=list, description="Programming languages detected.")
    test_frameworks: list[str] = Field(default_factory=list, description="Test frameworks detected.")
    ml_tools: list[str] = Field(default_factory=list, description="ML/experiment-tracking tools detected.")
    has_git: bool = Field(default=False, description="Whether a .git directory was found.")
    uses_docker: bool = Field(default=False, description="Whether a Dockerfile was found.")
    markers_found: list[str] = Field(
        default_factory=list,
        description="The raw marker files this profile was derived from.",
    )
