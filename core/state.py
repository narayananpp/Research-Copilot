from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing import Any, Annotated, Sequence
from typing_extensions import TypedDict, Dict
from pydantic import BaseModel, Field


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    research_gap_analyzer_message: Annotated[Sequence[BaseMessage], add_messages]
    related_works_agent_message: Annotated[Sequence[BaseMessage], add_messages]
    data: Dict[Any, Any]
    # router: str


class research_expander_schema(BaseModel):
    research_statement: str = Field(description="The final research statement output by LLM")


class related_works_agent_schema(BaseModel):
    # think: str = Field(description="The think output from LLM")
    literature_review: str = Field(description="Related works paragraph")


class novelty_analyzer_schema(BaseModel):
    think: str = Field(description="The think output from LLM")
    novelty: str = Field(description="Research gap")