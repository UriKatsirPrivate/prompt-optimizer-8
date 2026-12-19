"""Pipeline behavior tests, driven entirely by the deterministic FakeLLM."""

from app.config import Settings
from app.models import (
    ClarificationItem,
    ClarifyRequest,
    OptimizeRequest,
    TestPromptRequest,
    UseCaseProfile,
)
from app.pipeline import PromptOptimizer
from app.techniques import TECHNIQUES_BY_ID

from tests.conftest import FakeLLM

REQ = OptimizeRequest(
    use_case="Summarize legal contracts into risk bullet points",
    existing_prompt="Summarize this contract.",
)


async def test_all_eight_verdicts_present_and_sorted(optimizer):
    resp = await optimizer.optimize(REQ)
    ids = [v.technique_id for v in resp.techniques]
    assert ids == [f"{i:02d}" for i in range(1, 9)]


async def test_technique_ids_and_names_enforced_from_catalog(optimizer):
    resp = await optimizer.optimize(REQ)
    for v in resp.techniques:
        assert v.technique_id != "99"
        assert v.name == TECHNIQUES_BY_ID[v.technique_id].name
        assert v.name != "Wrong Name From Model"


async def test_irrelevant_verdicts_have_empty_application(optimizer):
    resp = await optimizer.optimize(REQ)
    irrelevant = [v for v in resp.techniques if not v.relevant]
    relevant = [v for v in resp.techniques if v.relevant]
    assert len(irrelevant) == 2
    assert all(v.application == "" for v in irrelevant)
    assert all(v.application for v in relevant)


async def test_no_revision_when_critic_approves(optimizer, fake_llm):
    resp = await optimizer.optimize(REQ)
    assert resp.revised is False
    assert resp.critic.approved is True
    assert len(fake_llm.calls_for("WriterOutput")) == 1


async def test_revision_loop_on_critic_rejection(settings):
    llm = FakeLLM(reject_critic_first_n=1)
    resp = await PromptOptimizer(llm, settings).optimize(REQ)
    assert resp.revised is True
    assert len(llm.calls_for("WriterOutput")) == 2
    assert len(llm.calls_for("CriticReport")) == 2
    assert resp.critic.approved is True


async def test_revision_bounded_by_settings():
    settings = Settings()
    assert settings.max_critic_revisions == 2
    llm = FakeLLM(reject_critic_first_n=5)
    resp = await PromptOptimizer(llm, settings).optimize(REQ)
    assert len(llm.calls_for("WriterOutput")) == 3
    assert resp.revised is True
    assert resp.critic.approved is False


async def test_response_shape(optimizer, settings):
    resp = await optimizer.optimize(REQ)
    assert isinstance(resp.optimized_prompt, str)
    assert resp.optimized_prompt
    assert resp.model == settings.model
    assert isinstance(resp.use_case_profile, UseCaseProfile)
    assert resp.design_notes


async def test_stakes_and_clarifications_forwarded_to_pipeline(fake_llm, settings):
    req = OptimizeRequest(
        use_case="Compute Q3 YoY revenue growth",
        stakes="high",
        clarifications=[
            ClarificationItem(question="Currency?", answer="USD millions"),
        ],
    )
    resp = await PromptOptimizer(fake_llm, settings).optimize(req)
    assert resp.stakes == "high"

    _, _, analyzer_user = fake_llm.calls_for("UseCaseProfile")[-1]
    _, _, writer_user = fake_llm.calls_for("WriterOutput")[-1]
    for payload in (analyzer_user, writer_user):
        assert "STAKES" in payload
        assert "high (" in payload
        assert "CLARIFICATIONS" in payload
        assert "USD millions" in payload


async def test_clarify_caps_questions_and_blanks_when_not_needed(settings):
    llm_needed = FakeLLM(needs_clarification=True)
    res_needed = await PromptOptimizer(llm_needed, settings).clarify(
        ClarifyRequest(use_case="Summarize stuff")
    )
    assert res_needed.needs_clarification is True
    assert len(res_needed.questions) == 3

    llm_clear = FakeLLM(needs_clarification=False)
    res_clear = await PromptOptimizer(llm_clear, settings).clarify(
        ClarifyRequest(use_case="Very specific detailed prompt use case")
    )
    assert res_clear.needs_clarification is False
    assert res_clear.questions == []


async def test_test_prompt_substitutes_placeholders(fake_llm, settings):
    opt = PromptOptimizer(fake_llm, settings)
    res = await opt.test_prompt(
        TestPromptRequest(
            prompt="Analyze:\n{{SOURCE_TEXT}}\nQuestion: {{QUESTION}}",
            variables={"SOURCE_TEXT": "Q3 revenue was $10M."},
            user_input="Also double check.",
        )
    )
    assert "Q3 revenue was $10M." in res.rendered_prompt
    assert "{{QUESTION}}" in res.rendered_prompt  # unfilled placeholder preserved
    assert res.rendered_prompt.endswith("Also double check.")
    assert res.output == "fake live gemini output"
    assert fake_llm.text_calls[-1]["max_output_tokens"] == settings.test_prompt_max_output_tokens
