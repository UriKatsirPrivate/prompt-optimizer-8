"""Pydantic contracts shared by the pipeline, the API layer, and the tests.

Field order inside the LLM-facing models is deliberate: reasoning fields come
BEFORE verdict fields, so the model spends tokens thinking before it commits
to an answer (technique #03 — answer last, not first — applied to ourselves).
"""

from typing import ClassVar, Literal

from pydantic import BaseModel, Field


class ClarificationItem(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    answer: str = Field(max_length=2000)


# --------------------------------------------------------------------------
# Pre-flight clarification stage
# --------------------------------------------------------------------------
class ClarifyQuestion(BaseModel):
    question: str = Field(description="Concise, high-leverage clarifying question")
    placeholder: str = Field(
        default="", description="Short example answer to guide the user"
    )


class ClarifyRequest(BaseModel):
    use_case: str = Field(min_length=1, max_length=12000)
    existing_prompt: str | None = Field(default=None, max_length=24000)
    stakes: Literal["standard", "high"] = "standard"


class ClarifyResponse(BaseModel):
    reasoning: str = Field(
        description="Assessment of whether critical details are missing or ambiguous"
    )
    needs_clarification: bool
    questions: list[ClarifyQuestion] = Field(
        default_factory=list,
        description="Up to 3 concise clarifying questions when needs_clarification is true",
    )


# --------------------------------------------------------------------------
# Stage 1 — use-case analyzer output
# --------------------------------------------------------------------------
class UseCaseProfile(BaseModel):
    summary: str = Field(description="One-paragraph restatement of the use case")
    task_type: str = Field(
        description="e.g. summarization, extraction, qa, classification, "
        "generation, codegen, math, agent"
    )
    involves_math: bool = Field(description="Arithmetic, dates, aggregation, units")
    involves_char_level: bool = Field(
        description="Spelling, counting characters, exact string manipulation"
    )
    factual_recall_risk: bool = Field(
        description="Depends on facts the model would have to recall from weights"
    )
    source_text_available: bool = Field(
        description="The user has (or could paste) source documents/data"
    )
    pattern_teachable: bool = Field(
        description="Output format/style could be taught with input->output examples"
    )
    reasoning_heavy: bool = Field(
        description="Requires multi-step reasoning rather than lookup or rewriting"
    )
    refusal_matters: bool = Field(
        description="A wrong-but-confident answer is costly; 'I don't know' is a "
        "valid and desirable outcome"
    )


# --------------------------------------------------------------------------
# Stage 2 — per-technique relevance judge output (one judge per technique,
# run in parallel)
# --------------------------------------------------------------------------
class TechniqueVerdict(BaseModel):
    technique_id: str = Field(description="'01'..'08', echoed from the brief")
    reason: str = Field(
        description="Why this technique does or does not apply to this use case, "
        "reasoned from the technique's first principle"
    )
    relevant: bool
    priority: int = Field(
        default=3, ge=1, le=5, description="1 = most important, 5 = marginal"
    )
    application: str = Field(
        default="",
        description="Concrete instruction for how to realize this technique in "
        "THIS prompt (empty when not relevant)",
    )
    # Filled from the catalog by the pipeline, never trusted from the model:
    name: str = ""


# --------------------------------------------------------------------------
# Stage 3 — prompt writer output
# --------------------------------------------------------------------------
class WriterOutput(BaseModel):
    design_notes: str = Field(
        description="How the selected techniques were woven into the prompt"
    )
    optimized_prompt: str = Field(description="The complete, ready-to-use prompt")


# --------------------------------------------------------------------------
# Stage 4 — critic output
# --------------------------------------------------------------------------
class CriticCheck(BaseModel):
    technique_id: str
    note: str = Field(description="Where/how the technique is (or isn't) realized")
    realized: bool


class CriticReport(BaseModel):
    checks: list[CriticCheck]
    feedback: str = Field(
        default="",
        description="Actionable rewrite instructions when not approved",
    )
    approved: bool


# --------------------------------------------------------------------------
# API request / response
# --------------------------------------------------------------------------
class OptimizeRequest(BaseModel):
    use_case: str = Field(
        min_length=1, max_length=12000, description="What the prompt is for"
    )
    existing_prompt: str | None = Field(
        default=None,
        max_length=24000,
        description="Current prompt to improve, if any",
    )
    stakes: Literal["standard", "high"] = Field(
        default="standard",
        description="Risk/stakes level of the task",
    )
    clarifications: list[ClarificationItem] = Field(
        default_factory=list,
        max_length=10,
        description="Optional Q&A clarifications provided before optimization",
    )


class OptimizeResponse(BaseModel):
    use_case: str
    existing_prompt: str | None = None
    optimized_prompt: str
    use_case_profile: UseCaseProfile
    techniques: list[TechniqueVerdict] = Field(
        description="All 8 verdicts — applied and skipped, each with its why"
    )
    critic: CriticReport
    revised: bool = Field(
        description="True if the writer had to revise after critic feedback"
    )
    design_notes: str
    model: str
    stakes: Literal["standard", "high"] = "standard"


# --------------------------------------------------------------------------
# Follow-up chat about a completed run
# --------------------------------------------------------------------------
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16000)


class ChatRequest(BaseModel):
    result: OptimizeResponse = Field(
        description="The completed run the conversation is about; "
        "optimized_prompt reflects any edits from earlier chat turns"
    )
    messages: list[ChatTurn] = Field(
        min_length=1, max_length=50, description="Conversation so far, latest user turn last"
    )


class ChatReply(BaseModel):
    reply: str = Field(description="Plain-text answer to the user")
    updated_prompt: str | None = Field(
        default=None,
        description="The COMPLETE revised prompt, only when the user asked "
        "for a modification",
    )
    critic: CriticReport | None = Field(
        default=None,
        description="Automatic Critic re-verification report when updated_prompt is returned",
    )


# --------------------------------------------------------------------------
# In-app live prompt runner ("Test this prompt")
# --------------------------------------------------------------------------
class TestPromptRequest(BaseModel):
    __test__: ClassVar[bool] = False
    prompt: str = Field(min_length=1, max_length=24000)
    variables: dict[str, str] = Field(default_factory=dict)
    user_input: str = Field(default="", max_length=12000)


class TestPromptResponse(BaseModel):
    __test__: ClassVar[bool] = False
    rendered_prompt: str
    output: str
    model: str
