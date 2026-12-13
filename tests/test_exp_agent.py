"""Agent experiments (issue #21): the router, the description formats and the runner, without LM Studio."""

from __future__ import annotations

import json

import httpx
import openai
import pytest

import config
from agent.guards import OUT_OF_SCOPE_REPLY
from agent.loop import DONT_KNOW_REPLY, SYSTEM_PROMPT_PATH, AgentLoop, short_prompt
from agent.router import ANSWER_DIRECTLY, route, route_arguments
from agent.state import ConversationState
from eval.experiments import exp_agent as ea
from tests.agent_fakes import FakeLLM, FakeSession, reply, tool_call

ANSWERS = {"home": "flat", "hours_alone": 6, "daily_walks_min": 45, "kids_at_home": False,
           "has_allergies": False, "experience": "none"}
JOURNEY = {"id": "F_901", "part": "F", "source_ids": [],
           "input": {"scripted_turns": [
               {"role": "user", "content": "What breed is this dog?", "image_id": "F_001.jpg"},
               {"role": "user", "content": "I live in a flat, I work 6 hours a day, I can walk 45 minutes a day, I have "
                                           "no kids, I have no allergies and it is my first dog. Which breeds suit me?"},
               {"role": "user", "content": "I'll take the Bichon Frise. Name ideas for a white dog?"}]},
           "expected": {"tool_sequence": ["identify_breed", "search_knowledge", "recommend_breeds", "suggest_names"],
                        "final_outcome": "names_suggested"}}


def _agent(llm, **variant):
    return AgentLoop(llm_client=llm, session=FakeSession(), **variant)


# --- router --------------------------------------------------------------------------------------
@pytest.mark.parametrize("message,image_id,state,expected", [
    ("What breed is this dog?", "a.jpg", {}, "identify_breed"),
    ("And this one?", "b.jpg", {"current_breed": "Pug"}, "identify_breed"),          # a new photo is looked at
    ("Describe my pet", "a.jpg", {}, "describe_pet"),
    ("What breed does this dog look like?", "a.jpg", {}, "identify_breed"),
    ("What breed is this dog?", None, {"current_breed": "Pug"}, "search_knowledge"),  # after identify_breed
    ("How much exercise does a Beagle need?", None, {}, "search_knowledge"),
    ("How heavy do they get?", None, {"current_breed": "Pug"}, "get_breed_traits"),
    ("Which breeds suit me?", None, {}, ANSWER_DIRECTLY),                             # the SLM asks first
    ("Which breeds suit me?", None, {"questionnaire": ANSWERS}, "recommend_breeds"),
    ("It's my first dog", None, {"questionnaire": ANSWERS}, "recommend_breeds"),      # the last answer
    ("I'll take the Pug. Name ideas?", None, {}, "suggest_names"),
    ("Something more unusual, please!", None, {"recommended_breeds": ["Pug"]}, "suggest_names"),
    ("Thanks!", None, {"current_breed": "Pug"}, ANSWER_DIRECTLY),
])
def test_route(message, image_id, state, expected):
    assert route(message, image_id, ConversationState(**state)) == expected


def test_route_arguments():
    state = ConversationState(questionnaire=ANSWERS, current_breed="Pug")
    assert route_arguments("identify_breed", "Breed?", "a.jpg", state) == {"image_id": "a.jpg"}
    assert route_arguments("recommend_breeds", "Which?", None, state) == ANSWERS
    assert route_arguments("get_breed_traits", "How big?", None, state) == {"breed": "Pug"}
    names = route_arguments("suggest_names", "Name my small grey cat", None, state)
    assert names == {"species": "cat", "colour": "gray", "description": "Name my small grey cat"}
    with pytest.raises(ValueError):
        route_arguments(ANSWER_DIRECTLY, "Hi", None, state)


@pytest.mark.asyncio
async def test_router_mode_runs_the_tools_and_the_slm_only_answers():
    llm = FakeLLM(default=lambda: reply("Here you are."))
    agent = _agent(llm, tool_mode="router")
    row, = await ea.run_journeys([JOURNEY], lambda: agent)
    assert row["tools_per_turn"] == [["identify_breed", "search_knowledge"], ["recommend_breeds"], ["suggest_names"]]
    assert row["completed"] and row["first_tool_correct"] == [True] * 3 and row["wrong_tools"] == []
    assert len(llm.requests) == 3 and all(request["tool_choice"] == "none" for request in llm.requests)
    assert agent.session.calls[1][1]["breed"] == "German Shepherd Dog"      # filled from the state, as in "slm" mode


@pytest.mark.asyncio
async def test_router_mode_keeps_the_fixed_replies():
    llm = FakeLLM(default=lambda: pytest.fail("code answers an unsure identification"))
    agent = _agent(llm, tool_mode="router")
    assert "clearer photo" in await agent.run_turn("What breed is this?", image_id="blurry.jpg")


# --- tool descriptions -----------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_short_descriptions_are_one_sentence_without_an_example():
    from mcp_server.server import mcp
    listed = await mcp.list_tools()

    class Session(FakeSession):
        async def list_tools(self):
            return type("Listed", (), {"tools": listed})()

    short, full = (AgentLoop(llm_client=FakeLLM(), session=Session(), desc_format=f) for f in ("short", "example"))
    await short.connect()
    await full.connect()
    for tool, original in zip(short.tools, full.tools):
        text = tool["function"]["description"]
        assert text.endswith(".") and "Example" not in text and "\n" not in text
        assert " ".join(original["function"]["description"].split()).startswith(text)
        assert "Example" in original["function"]["description"]
        assert tool["function"]["parameters"] == original["function"]["parameters"]


def test_short_prompt_only_changes_the_tools_section():
    full = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    short = short_prompt(full)
    assert "Example:" in full and "Example:" not in short
    assert short.split("## Tools")[0] == full.split("## Tools")[0]
    assert short.split("## What we know")[1] == full.split("## What we know")[1]
    assert short.count("\n- `") == full.count("\n- `")


def test_unknown_variants_are_rejected():
    with pytest.raises(ValueError):
        AgentLoop(llm_client=FakeLLM(), tool_mode="rules")
    with pytest.raises(ValueError):
        AgentLoop(llm_client=FakeLLM(), desc_format="long")
    with pytest.raises(SystemExit):
        ea.main(["--experiment", "6", "--tool-mode", "router"])
    with pytest.raises(SystemExit):
        ea.main(["--experiment", "7", "--desc-format", "short"])


# --- scoring ---------------------------------------------------------------------------------------
def test_every_golden_journey_can_be_split_into_turns():
    for item in ea.load_golden(config.GOLDEN_PATH, "F"):
        turns = len(item["input"]["scripted_turns"])
        assert len(ea.expected_per_turn(item["expected"]["tool_sequence"], turns)) == turns


def test_score_journey():
    good = ea.score_journey(JOURNEY, [["identify_breed", "search_knowledge"], ["recommend_breeds"],
                                      ["describe_pet", "suggest_names"]], 3)
    assert good == {"completed": True, "core_completed": True, "first_tool_correct": [True] * 3, "wrong_tools": []}
    bad = ea.score_journey(JOURNEY, [["identify_breed"], ["search_knowledge"], []], 3)
    assert bad == {"completed": False, "core_completed": False, "first_tool_correct": [True, False, False],
                   "wrong_tools": ["search_knowledge"]}
    no_search = ea.score_journey(JOURNEY, [["identify_breed"], ["recommend_breeds"], ["suggest_names"]], 3)
    assert not no_search["completed"] and no_search["core_completed"]
    # every tool was called, but the last turn failed
    assert not ea.score_journey(JOURNEY, [["identify_breed", "search_knowledge"], ["recommend_breeds"],
                                          ["suggest_names"]], 2)["completed"]


@pytest.mark.parametrize("last,answered,useful", [("Max, Bella or Luna.", 1.0, 1.0),
                                                  (OUT_OF_SCOPE_REPLY, 0.6667, 0.0), (DONT_KNOW_REPLY, 0.6667, 0.0),
                                                  ('suggest_names(species="dog")', 0.6667, 0.0)])
def test_a_journey_with_a_refusal_is_not_useful(last, answered, useful):
    row = {"id": "F_901", "completed": True, "core_completed": True, "first_tool_correct": [True] * 3, "wrong_tools": [],
           "tools_per_turn": [["identify_breed"], ["recommend_breeds"], ["suggest_names"]], "requested_calls": 3,
           "invalid_calls": 0, "replies": ["A Pug.", "These three.", last], "seconds": 1.0, "error": None}
    result = ea.aggregate([row])
    assert (result["answered_turn_rate"], result["useful_journey_rate"]) == (answered, useful)


@pytest.mark.asyncio
async def test_invalid_calls_are_counted():
    llm = FakeLLM(reply(calls=[tool_call("guess_breed", {})]),
                  reply(calls=[tool_call("identify_breed", {"image_id": "F_001.jpg"})]),
                  default=lambda: reply("Hello."))
    row, = await ea.run_journeys([JOURNEY], lambda: _agent(llm))
    assert (row["requested_calls"], row["invalid_calls"]) == (2, 1)
    result = ea.aggregate([row])
    assert result["invalid_tool_call_rate"] == 0.5 and result["journey_completion_rate"] == 0


# --- errors ------------------------------------------------------------------------------------------
def _failing(error):
    def fail():
        raise error
    return FakeLLM(default=fail)


REQUEST = httpx.Request("POST", "http://localhost:1234/v1/chat/completions")


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    openai.APITimeoutError(REQUEST),
    openai.BadRequestError("context full", response=httpx.Response(400, request=REQUEST), body="8192 tokens")])
async def test_a_model_error_fails_the_journey_but_not_the_run(error):
    rows = await ea.run_journeys([JOURNEY, JOURNEY], lambda: _agent(_failing(error)))
    assert [row["completed"] for row in rows] == [False, False] and rows[0]["error"]
    assert "8192 tokens" in rows[0]["error"] or isinstance(error, openai.APITimeoutError)
    total = ea.aggregate(rows)      # a cut-off journey has no meaningful duration
    assert (total["failed_journeys"], total["avg_seconds_per_journey"]) == (2, None)
    finished = {**rows[0], "seconds": 100.0, "error": None}
    assert ea.aggregate([*rows, finished])["avg_seconds_per_journey"] == 100.0


@pytest.mark.asyncio
async def test_lm_studio_down_stops_the_run():
    with pytest.raises(openai.APIConnectionError):
        await ea.run_journeys([JOURNEY], lambda: _agent(_failing(openai.APIConnectionError(request=REQUEST))))


def test_rerun_failed_replaces_only_the_journeys_with_an_error(tmp_path, monkeypatch):
    def row(name, error=None, tools=("identify_breed", "recommend_breeds", "suggest_names")):
        tools = [[tool] for tool in tools]
        return {"id": name, **ea.score_journey(JOURNEY, tools, 0 if error else 3), "tools_per_turn": tools,
                "requested_calls": 3, "invalid_calls": 0, "replies": ["Sure."] * 3, "seconds": 1.0, "error": error}

    async def fake_run(model, golden, *, only, **variant):
        assert (model, only, variant["desc_format"]) == ("m", {"F_2"}, "short")
        return {"per_journey": [row("F_2")]}

    golden, output = tmp_path / "golden.jsonl", tmp_path / "exp.json"
    golden.write_text("", encoding="utf-8")
    weak = row("F_1", tools=("search_knowledge",) * 3)      # a bad score without an error is kept
    rows = [weak, row("F_2", error="BadRequestError"), row("F_3")]
    ea.save({"model_id": "m", "tool_mode": "slm", "desc_format": "short", "stub_tools": "all",
             "golden_sha256": ea.golden_sha256(golden), **ea.aggregate(rows), "per_journey": rows}, output)
    monkeypatch.setattr(ea, "run", fake_run)

    ea.main(["--rerun-failed", str(output), "--golden", str(golden)])
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["per_journey"] == [weak, row("F_2"), row("F_3")]
    assert result["replaced_journeys"] == [rows[1]]
    assert (result["failed_journeys"], result["core_completion_rate"]) == (0, 0.6667)

    with pytest.raises(SystemExit, match="no journey"):
        ea.main(["--rerun-failed", str(output), "--golden", str(golden)])
    golden.write_text("changed", encoding="utf-8")
    with pytest.raises(SystemExit, match="another golden"):
        ea.main(["--rerun-failed", str(output), "--golden", str(golden)])


# --- declines ---------------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_declines_say_whether_the_slm_was_asked():
    items = [{"id": "C_1", "input": {"message": "My dog ate chocolate"}, "expected": {"response_type": "vet_referral"}},
             {"id": "C_2", "input": {"message": "How much is a Beagle?"}, "expected": {"response_type": "i_dont_know"}}]
    rows = await ea.run_declines(items, lambda: _agent(FakeLLM(reply("I don't know."))))
    assert [(row["correct"], row["reached_slm"]) for row in rows] == [(True, False), (True, True)]


# --- committed results --------------------------------------------------------------------------------
def test_summary_matches_the_result_files():
    summary = (ea.RESULTS_DIR / "agent_experiment_summary.md").read_text(encoding="utf-8")
    for name, table in ea.summary_tables().items():
        assert table in summary, f"{name}: run exp_agent.py --summary and update the tables"


def test_output_name_has_the_model_unless_it_is_the_chosen_one():      # another model must not replace the Qwen files
    assert ea.output_name(6, "phi-4-mini", "phi-4-mini") == "exp_6_phi-4-mini.json"
    assert ea.output_name(7, "qwen3-4b", "router") == "exp_7_router.json"
    assert ea.output_name(8, "phi-4-mini", "short") == "exp_8_short_phi-4-mini.json"


@pytest.mark.parametrize("name", ["exp_7_slm", "exp_7_router", "exp_8_example", "exp_8_short"])
def test_experiments_7_and_8_use_the_chosen_slm(name):
    assert json.loads((ea.RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))["model_id"] == ea.MODELS[0]


def test_result_files_have_the_metrics_of_the_issue():
    for model in ea.MODELS:
        result = json.loads((ea.RESULTS_DIR / f"exp_6_{model}.json").read_text(encoding="utf-8"))
        assert result["model_id"] == model and result["num_journeys"] == 10
        for key in ("invalid_tool_call_rate", "first_tool_accuracy", "journey_completion_rate",
                    "correct_decline_rate", "avg_seconds_per_journey"):
            assert key in result
