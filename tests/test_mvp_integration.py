"""Issue #18: the MVP journey (photo -> breed -> fit questionnaire -> names) with a mocked LM Studio
and a mocked MCP session, plus the Chainlit helpers that sit on top of it.

FakeLLM plays the SLM (scripted tool calls and answers); FakeSession answers from the stub tools.
The expected tool order is the one of the golden Part F journeys.
"""

from __future__ import annotations

import pytest

from app.app import _breed_card, format_breed_card
from tests.agent_fakes import FakeLLM, make_agent, reply, tool_call

PHOTO = "test.jpg"
QUESTIONNAIRE = {"home": "flat", "hours_alone": 6, "daily_walks_min": 45, "kids_at_home": False,
                 "has_allergies": False, "experience": "none"}


def _journey_llm() -> FakeLLM:
    return FakeLLM(
        # turn 1: photo -> identify_breed -> search_knowledge -> cited answer
        reply(calls=[tool_call("identify_breed", {"image_id": PHOTO})]),
        reply(calls=[tool_call("search_knowledge", {"query": "what is it like", "section": "Overview"})]),
        reply("A German Shepherd Dog [kb:german-shepherd-dog:overview:0]."),
        # turn 2: questionnaire -> recommend_breeds
        reply(calls=[tool_call("recommend_breeds", QUESTIONNAIRE)]),
        reply("These three breeds fit a flat and a first-time owner."),
        # turn 3: pick a breed -> describe_pet -> suggest_names
        reply(calls=[tool_call("describe_pet", {"image_id": PHOTO})]),
        reply(calls=[tool_call("suggest_names", {"species": "dog", "colour": None, "description": "a dog"})]),
        reply("Here are five name ideas."),
    )


@pytest.mark.asyncio
async def test_three_turn_journey_follows_the_expected_tool_sequence():
    agent, session = make_agent(_journey_llm())

    await agent.run_turn("What breed is this dog?", image_id=PHOTO)
    await agent.run_turn("I live in a flat, work 6 hours away, walk 45 minutes, no kids, no allergies, "
                         "first dog. Which breeds suit me?")
    final = await agent.run_turn("I'll take the German Shepherd. Name ideas?")

    assert [name for name, _ in session.calls] == ["identify_breed", "search_knowledge", "recommend_breeds",
                                                   "describe_pet", "suggest_names"]
    assert [entry.tool for entry in agent.trace] == [name for name, _ in session.calls]
    assert final == "Here are five name ideas."
    assert agent.state.current_breed == "German Shepherd Dog"
    assert agent.state.questionnaire == QUESTIONNAIRE


@pytest.mark.asyncio
async def test_rejected_names_are_excluded_on_the_second_suggestion():
    llm = FakeLLM(
        reply(calls=[tool_call("describe_pet", {"image_id": PHOTO})]),
        reply(calls=[tool_call("suggest_names", {"species": "dog", "colour": None, "description": "a dog"})]),
        reply("Max, Bella, Luna, Rocky, Daisy."),
        reply(calls=[tool_call("suggest_names", {"species": "dog", "colour": None, "description": "a dog",
                                                 "exclude_names": ["Max", "Bella"]})]),
        reply("Something rarer."),
    )
    agent, session = make_agent(llm)

    await agent.run_turn("Name ideas for this pup?", image_id=PHOTO)
    await agent.run_turn("Something more unusual, not Max or Bella.")

    assert [name for name, _ in session.calls] == ["describe_pet", "suggest_names", "suggest_names"]
    assert session.calls[-1][1]["exclude_names"] == ["Max", "Bella"]
    assert agent.state.rejected_names == ["Max", "Bella"]


@pytest.mark.asyncio
async def test_turn_results_hold_only_the_current_turn():
    agent, _ = make_agent(_journey_llm())

    await agent.run_turn("What breed is this dog?", image_id=PHOTO)
    assert [tool for tool, _ in agent.turn_results] == ["identify_breed", "search_knowledge"]

    await agent.run_turn("I live in a flat. Which breeds suit me?")
    assert [tool for tool, _ in agent.turn_results] == ["recommend_breeds"]


@pytest.mark.asyncio
async def test_reset_clears_the_conversation_but_keeps_the_connection():
    agent, session = make_agent(_journey_llm())
    await agent.run_turn("What breed is this dog?", image_id=PHOTO)
    old_session_id = agent.session_id
    assert agent.state.current_breed and agent.messages and agent.image_ids and agent.trace

    agent.reset()

    assert agent.state.current_breed is None and agent.state.questionnaire == {}
    assert agent.state.rejected_names == []
    assert agent.messages == [] and agent.image_ids == set() and agent.trace == []
    assert agent.turn == 0 and agent.turn_results == []
    assert agent.session_id != old_session_id
    assert agent.session is session


# --- Breed card ----------------------------------------------------------------------------------
def test_breed_card_lists_name_confidence_and_traits():
    card = format_breed_card("Border Collie", 0.912, {"energy": 5, "shedding": 3, "grooming": None,
                                                      "height_cm_min": 46, "height_cm_max": 56,
                                                      "weight_kg_min": 14, "weight_kg_max": 20})
    assert card.splitlines()[0] == "### Border Collie"
    assert "91%" in card
    assert "- Energy: 5/5" in card and "- Shedding: 3/5" in card
    assert "Grooming" not in card                     # a missing score is left out, not shown as None
    assert "- Height: 46-56 cm" in card and "- Weight: 14-20 kg" in card


def test_breed_card_without_traits_still_shows_name_and_confidence():
    assert format_breed_card("Dingo", 0.8, None) == "### Dingo\nConfidence: **80%**"


@pytest.mark.asyncio
async def test_card_is_built_after_a_confident_identification():
    agent, _ = make_agent(FakeLLM(reply(calls=[tool_call("identify_breed", {"image_id": PHOTO})]),
                                  reply("It is a German Shepherd Dog.")))
    await agent.run_turn("What breed is this dog?", image_id=PHOTO)

    card = await _breed_card(agent)

    assert card is not None and card.startswith("### German Shepherd Dog")
    assert "91%" in card
    assert "- Energy:" in card                        # traits came from an extra get_breed_traits lookup


@pytest.mark.asyncio
async def test_no_card_without_an_identification():
    agent, _ = make_agent(FakeLLM(reply("Hello!")))
    await agent.run_turn("Hi")
    assert await _breed_card(agent) is None
