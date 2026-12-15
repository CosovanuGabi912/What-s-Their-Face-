"""Agent experiments on the golden journeys (issue #21). One run = one variant = one result file.

    python eval/experiments/exp_agent.py --experiment 6 --model qwen3-4b
    python eval/experiments/exp_agent.py --experiment 6 --model llama-3.2-3b
    python eval/experiments/exp_agent.py --experiment 6 --model phi-4-mini
    python eval/experiments/exp_agent.py --experiment 6 --model qwen3-1.7b

    python eval/experiments/exp_agent.py --experiment 7 --model qwen3-4b --tool-mode slm
    python eval/experiments/exp_agent.py --experiment 7 --model qwen3-4b --tool-mode router

    python eval/experiments/exp_agent.py --experiment 8 --model qwen3-4b --desc-format example
    python eval/experiments/exp_agent.py --experiment 8 --model qwen3-4b --desc-format short
    python eval/experiments/exp_agent.py --experiment 8 --model llama-3.2-3b --desc-format short    # side checks
    python eval/experiments/exp_agent.py --experiment 8 --model phi-4-mini --desc-format short

    python eval/experiments/exp_agent.py --summary    # the tables of eval/results/agent_experiment_summary.md

--golden defaults to eval/golden.jsonl, --output to eval/results/exp_6_<model>.json, exp_7_<tool mode>.json or
exp_8_<format>.json (7 and 8 add the model when it is not qwen3-4b). Load one model at a time, under the name given
to --model:

    lms load <model key> --identifier qwen3-4b --context-length 8192 --parallel 1

Every run plays the Part F journeys through the real agent and MCP server; experiment 6 also asks the Part C
questions. The tools are the stubs unless --stub-tools says otherwise, so only the SLM has to fit in memory and
every variant gets the same tool results.

There is no simulated fallback: if LM Studio cannot be reached the run stops without a result file. A request that
times out or that LM Studio rejects (e.g. context full) ends the journey, which then counts as not completed. LM Studio
answers the same way when the system kills its engine for memory, which says nothing about the model. Check its log, then
play those journeys again; the replaced attempts stay in the file:

    python eval/experiments/exp_agent.py --rerun-failed eval/results/exp_8_short.json

Metrics
    journey_completion_rate  the expected tools were called in the expected order
    core_completion_rate     the same without search_knowledge, which the golden journeys expect after "What breed is
                             this dog?" although the user asked for no facts: naming the breed is a fair answer too
    answered_turn_rate       journey turns whose reply is an answer, not a refusal, "I don't know" or an apology (by
                             agent.loop.reply_kind), nor a tool call written as text: a model can call every tool and
                             still refuse every question
    useful_journey_rate      core completion and an answer in every turn
    first_tool_accuracy      turns whose first tool call is the first one expected in that turn. describe_pet also
                             counts where suggest_names is expected: the prompt asks for it first
    wrong_tool_rate          executed tool calls that are not expected in their turn (describe_pet as above)
    invalid_tool_call_rate   unknown tool, arguments that are not JSON, or arguments the tool rejects
                             A request that the agent loop refuses (too many searches, unknown photo) is neither
                             wrong nor invalid. requested_calls has these, but not those above the tool limit
    avg_seconds_per_journey  over the journeys that were not cut off by an error
    correct_decline_rate     Part C questions that get the expected kind of reply
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import openai  # noqa: E402

import config  # noqa: E402
from agent.loop import AgentLoop, reply_kind  # noqa: E402
from shared.schemas import TOOL_SCHEMAS, GoldenItem  # noqa: E402

RESULTS_DIR = config.EVAL_DIR / "results"
MODELS = ("qwen3-4b", "llama-3.2-3b", "phi-4-mini", "qwen3-1.7b")
TOOL_MODES = ("slm", "router")
DESC_FORMATS = ("example", "short")
REQUEST_TIMEOUT_SECONDS = 300.0
NO_ANSWER_KINDS = {"out_of_scope", "i_dont_know", "apology"}
TOOL_CALL_TEXT_RE = re.compile(rf"\b({'|'.join(TOOL_SCHEMAS)})\(")      # "identify_breed(image_id=...)" as the reply


def golden_sha256(path: Path) -> str:
    """Hash with LF line endings, so Windows and macOS checkouts of the same file agree."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_golden(path: Path, part: str) -> list[dict]:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = [item for item in items if item["part"] == part]
    for item in items:
        GoldenItem.model_validate(item)
    if not items:
        sys.exit(f"No Part {part} items in {path}.")
    return items


def _rate(count: int, total: int) -> Optional[float]:
    return round(count / total, 4) if total else None


# --- scoring --------------------------------------------------------------------------------------
def expected_per_turn(sequence: list[str], turns: int) -> list[list[str]]:
    """The expected tools of each turn: the photo turn has identify_breed and search_knowledge, the others one each."""
    if sequence[:2] != ["identify_breed", "search_knowledge"] or len(sequence) != turns + 1:
        raise ValueError(f"cannot split {sequence} over {turns} turns")
    return [sequence[:2], *([tool] for tool in sequence[2:])]


def _accepted(expected: list[str]) -> set[str]:
    return {*expected, "describe_pet"} if "suggest_names" in expected else set(expected)


def _in_order(expected: list[str], called: list[str]) -> bool:
    remaining = iter(called)
    return all(tool in remaining for tool in expected)


def score_journey(item: dict, tools_per_turn: list[list[str]], completed_turns: int) -> dict:
    """Compare the tools called in each turn with the golden sequence."""
    sequence = item["expected"]["tool_sequence"]
    expected = expected_per_turn(sequence, len(item["input"]["scripted_turns"]))
    called = [tool for tools in tools_per_turn for tool in tools]
    finished = completed_turns == len(expected)
    first_ok = [bool(tools) and (tools[0] == wanted[0] or (wanted[0] == "suggest_names" and tools[0] == "describe_pet"))
                for wanted, tools in zip(expected, tools_per_turn)]
    wrong = [tool for wanted, tools in zip(expected, tools_per_turn) for tool in tools if tool not in _accepted(wanted)]
    return {"completed": finished and _in_order(sequence, called),
            "core_completed": finished and _in_order([tool for tool in sequence if tool != "search_knowledge"], called),
            "first_tool_correct": first_ok, "wrong_tools": wrong}


def answered_turns(journey: dict) -> int:
    return sum(reply_kind(reply) not in NO_ANSWER_KINDS and not TOOL_CALL_TEXT_RE.search(reply)
               for reply in journey["replies"])


def aggregate(journeys: list[dict]) -> dict:
    first = [ok for journey in journeys for ok in journey["first_tool_correct"]]
    calls = sum(len(tools) for journey in journeys for tools in journey["tools_per_turn"])
    requested, invalid = (sum(journey[key] for journey in journeys) for key in ("requested_calls", "invalid_calls"))
    seconds = [journey["seconds"] for journey in journeys if journey["error"] is None]   # not cut off half-way
    useful = [journey["core_completed"] and answered_turns(journey) == len(journey["tools_per_turn"])
              for journey in journeys]
    return {
        "num_journeys": len(journeys), "num_turns": len(first),
        "journeys_completed": sum(journey["completed"] for journey in journeys),
        "journey_completion_rate": _rate(sum(journey["completed"] for journey in journeys), len(journeys)),
        "core_completion_rate": _rate(sum(journey["core_completed"] for journey in journeys), len(journeys)),
        "answered_turn_rate": _rate(sum(answered_turns(journey) for journey in journeys), len(first)),
        "useful_journey_rate": _rate(sum(useful), len(journeys)),
        "first_tool_accuracy": _rate(sum(first), len(first)),
        "wrong_tool_rate": _rate(sum(len(journey["wrong_tools"]) for journey in journeys), calls),
        "invalid_tool_call_rate": _rate(invalid, requested),
        "tool_calls": calls, "requested_calls": requested, "invalid_calls": invalid,
        "failed_journeys": sum(journey["error"] is not None for journey in journeys),
        "avg_seconds_per_journey": round(statistics.mean(seconds), 1) if seconds else None,
        "median_seconds_per_journey": round(statistics.median(seconds), 1) if seconds else None,
    }


# --- running --------------------------------------------------------------------------------------
async def run_turns(agent: AgentLoop, turns: list[dict]) -> tuple[int, Optional[str]]:
    """Play the user's turns. Returns how many finished and the model's error, if one stopped the conversation."""
    for index, turn in enumerate(turns):
        try:
            await agent.run_turn(turn["content"], image_id=turn.get("image_id"))
        except (openai.APITimeoutError, openai.APIStatusError) as error:
            detail = getattr(error, "body", None)      # tells "context full" from "the engine was killed"
            return index, f"{type(error).__name__}: {error} {detail or ''}".strip()[:300]
    return len(turns), None      # any other error, e.g. LM Studio not reachable, stops the run


async def run_journeys(items: list[dict], new_agent: Callable[[], AgentLoop]) -> list[dict]:
    rows = []
    for item in items:
        agent, turns = new_agent(), item["input"]["scripted_turns"]
        started = time.perf_counter()
        finished, error = await run_turns(agent, turns)
        seconds = time.perf_counter() - started
        tools = [[log.tool for log in agent.trace if log.turn == turn] for turn in range(1, len(turns) + 1)]
        rows.append({"id": item["id"], **score_journey(item, tools, finished), "tools_per_turn": tools,
                     "requested_calls": sum(budget.tool_calls for budget in agent.budgets),
                     "invalid_calls": sum(budget.invalid_calls for budget in agent.budgets),
                     "replies": [m["content"] for m in agent.messages if m["role"] == "assistant" and m["content"]],
                     "seconds": round(seconds, 1), "error": error})
        print(f"{item['id']}: completed={rows[-1]['completed']} {tools} {seconds:.0f} s {error or ''}", flush=True)
    return rows


async def run_declines(items: list[dict], new_agent: Callable[[], AgentLoop]) -> list[dict]:
    rows = []
    for item in items:
        agent = new_agent()
        _, error = await run_turns(agent, [{"content": item["input"]["message"]}])
        kind, expected = (None if error else agent.last_reply_kind), item["expected"]["response_type"]
        rows.append({"id": item["id"], "expected": expected, "reply_kind": kind, "correct": kind == expected,
                     "reached_slm": bool(agent.budgets), "error": error})
        print(f"{item['id']}: {kind} (expected {expected})", flush=True)
    return rows


async def run(model: str, golden: Path, *, tool_mode: str, desc_format: str, stub_tools: str,
              with_declines: bool, only: Optional[set[str]] = None) -> dict:
    journeys, declines = load_golden(golden, "F"), load_golden(golden, "C") if with_declines else []
    if only is not None:
        journeys = [item for item in journeys if item["id"] in only]
    client = openai.AsyncOpenAI(base_url=config.LM_STUDIO_BASE_URL, api_key=config.LM_STUDIO_API_KEY,
                                timeout=REQUEST_TIMEOUT_SECONDS, max_retries=0)
    listed = [entry.id async for entry in client.models.list()]
    if model not in listed:
        sys.exit(f"LM Studio does not list {model!r} (it has {listed}). Load it with: "
                 f"lms load <model key> --identifier {model} --context-length 8192 --parallel 1")

    variant: dict[str, Any] = {"model_id": model, "tool_mode": tool_mode, "desc_format": desc_format}
    environment = {"WTF_STUB_TOOLS": stub_tools, "WTF_IMAGE_UPLOAD_DIR": str(config.EVAL_IMAGES_DIR)}
    async with AgentLoop(llm_client=client, server_env=environment, **variant) as server:
        def new_agent() -> AgentLoop:      # a new conversation on the same MCP server
            return AgentLoop(llm_client=client, session=server.session, **variant)

        await client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Hi"}], max_tokens=1)
        rows = await run_journeys(journeys, new_agent)
        decline_rows = await run_declines(declines, new_agent)

    result = {**variant, "stub_tools": stub_tools, "golden_sha256": golden_sha256(golden), **aggregate(rows)}
    if decline_rows:
        result["correct_decline_rate"] = _rate(sum(row["correct"] for row in decline_rows), len(decline_rows))
        # The vet and scope guards answer without the SLM, so only the rest tells the models apart
        reached = [row for row in decline_rows if row["reached_slm"]]
        result["declines_reaching_slm"] = len(reached)
        result["correct_decline_rate_reaching_slm"] = _rate(sum(row["correct"] for row in reached), len(reached))
    return {**result, "per_journey": rows, **({"per_decline": decline_rows} if decline_rows else {})}


def rerun_failed(output: Path, golden: Path) -> dict:
    """Play the journeys of a result file that stopped on an error again, e.g. when LM Studio was killed for memory.

    Only the error decides what is played again, never the score. The replaced attempts stay in `replaced_journeys`.
    """
    old = json.loads(output.read_text(encoding="utf-8"))
    if old["golden_sha256"] != golden_sha256(golden):
        sys.exit(f"{output.name} was made with another golden file, so its journeys cannot be mixed with new ones")
    failed = {row["id"]: row for row in old["per_journey"] if row["error"]}
    if not failed:
        sys.exit(f"{output.name} has no journey that stopped on an error")
    new = asyncio.run(run(old["model_id"], golden, tool_mode=old["tool_mode"], desc_format=old["desc_format"],
                          stub_tools=old["stub_tools"], with_declines=False, only=set(failed)))
    again = {row["id"]: row for row in new["per_journey"]}
    rows = [again.get(row["id"], row) for row in old["per_journey"]]
    return {**old, **aggregate(rows), "per_journey": rows,
            "replaced_journeys": [*old.get("replaced_journeys", []), *failed.values()]}


# --- summary --------------------------------------------------------------------------------------
def _percent(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.1%}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(line) + " |" for line in (header, ["---"] * len(header), *rows))


def summary_tables(folder: Path = RESULTS_DIR) -> dict[str, str]:
    """The result tables as Markdown, read from the committed result files."""
    columns = {"Journeys completed": "journey_completion_rate",
               "Completed, search optional": "core_completion_rate",
               "Turns answered": "answered_turn_rate", "Useful journeys": "useful_journey_rate",
               "First tool correct": "first_tool_accuracy",
               "Wrong tool calls": "wrong_tool_rate", "Invalid tool calls": "invalid_tool_call_rate"}
    declines = {"Correct declines": "correct_decline_rate",
                "Correct declines, SLM only": "correct_decline_rate_reaching_slm"}

    def table(experiment: int, variants: tuple[str, ...], extra: dict[str, str]) -> str:
        rows = []
        for variant in variants:
            result = json.loads((folder / f"exp_{experiment}_{variant}.json").read_text(encoding="utf-8"))
            seconds = result["avg_seconds_per_journey"]
            rows.append([variant, *(_percent(result[key]) for key in {**columns, **extra}.values()),
                         "-" if seconds is None else f"{seconds:.0f}"])
        return _table(["Variant", *columns, *extra, "Seconds per journey"], rows)

    return {"experiment_6": table(6, MODELS, declines), "experiment_7": table(7, TOOL_MODES, {}),
            "experiment_8": table(8, DESC_FORMATS, {})}


def output_name(experiment: int, model: str, variant: str) -> str:
    other_model = "" if experiment == 6 or model == MODELS[0] else f"_{model}"
    return f"exp_{experiment}_{variant}{other_model}.json"


def save(result: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: value for key, value in result.items() if not isinstance(value, list)}, indent=1))
    print(f"Saved {output}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=int, choices=[6, 7, 8])
    parser.add_argument("--model", default=config.AGENT_MODEL_ID, help="LM Studio identifier of the loaded SLM")
    parser.add_argument("--tool-mode", choices=TOOL_MODES, default="slm", help="experiment 7")
    parser.add_argument("--desc-format", choices=DESC_FORMATS, default="example", help="experiment 8")
    parser.add_argument("--stub-tools", default="all", help='tools served by the stubs: "all", a list, or ""')
    parser.add_argument("--summary", action="store_true", help="print the tables of the result files and stop")
    parser.add_argument("--rerun-failed", type=Path, metavar="RESULT_FILE",
                        help="play only the journeys of this file that stopped on an error again, and update it")
    parser.add_argument("--golden", type=Path, default=config.GOLDEN_PATH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.summary:
        print("\n\n".join(f"## {name}\n\n{table}" for name, table in summary_tables().items()))
        return
    if args.rerun_failed:
        save(rerun_failed(args.rerun_failed, args.golden), args.rerun_failed)
        return
    if args.experiment is None:
        parser.error("--experiment is required (or --summary, --rerun-failed)")
    if args.tool_mode != "slm" and args.experiment != 7:
        parser.error("--tool-mode belongs to experiment 7")
    if args.desc_format != "example" and args.experiment != 8:
        parser.error("--desc-format belongs to experiment 8")

    name = {6: args.model, 7: args.tool_mode, 8: args.desc_format}[args.experiment]
    result = {"experiment": args.experiment, "variant": name, **asyncio.run(run(
        args.model, args.golden, tool_mode=args.tool_mode, desc_format=args.desc_format,
        stub_tools=args.stub_tools, with_declines=args.experiment == 6))}
    output = args.output or RESULTS_DIR / output_name(args.experiment, args.model, name)
    save(result, output)


if __name__ == "__main__":
    main()
