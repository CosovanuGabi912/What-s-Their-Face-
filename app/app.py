"""Chainlit UI shell (issue #13): chat with text and photo upload, wired to the AgentLoop.

Run from the repository root:  chainlit run app/app.py

Photos are re-encoded to RGB JPEG and saved once as IMAGE_UPLOAD_DIR/<image_id>. Only that plain file
name goes to the AgentLoop and MCP, never bytes, base64 or a path (shared/images.py).

The AgentLoop must be opened and closed by the same asyncio task (its MCP stdio client is bound to it),
but Chainlit calls the handlers below from different tasks. So one small task per chat session owns the
loop (`_own_agent`); the handlers only call `run_turn` on it.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `chainlit run app/app.py` does not put the repository root on the path
    sys.path.insert(0, str(ROOT))

import chainlit as cl  # noqa: E402
import openai  # noqa: E402

from agent.loop import AgentLoop  # noqa: E402
from shared.images import save_as_jpeg  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_PHOTO_QUESTION = "What breed is this dog?"   # used when a photo is sent without any text
ERROR_REPLY = ("Sorry, I could not get an answer. Check that LM Studio is running with the agent model "
               "loaded, then try again.")
BAD_IMAGE_REPLY = "I could not read that file as a photo. Please send a JPEG, PNG, WebP or HEIC image."
LM_STUDIO_DOWN_REPLY = ("I cannot reach LM Studio. Please start LM Studio, load the agent model and turn on its "
                        "local server, then send your message again.")
START_OVER_ACTION = "start_over"
START_OVER_REPLY = "Starting over. Send a photo of a dog or ask me anything about dog breeds."
_TRAIT_LABELS = (("energy", "Energy"), ("shedding", "Shedding"), ("grooming", "Grooming"),
                 ("trainability", "Trainability"), ("demeanor", "Demeanor"))


def save_upload(element: cl.Image, upload_dir: Path | None = None) -> str:
    """Save an uploaded photo as an RGB JPEG in IMAGE_UPLOAD_DIR and return its image_id (file name only).

    Raises ValueError if the file is not an image.
    """
    data = element.content
    if data is None and element.path:
        data = Path(element.path).read_bytes()
    if not data:
        raise ValueError("The uploaded element has no content")
    return save_as_jpeg(data, upload_dir)


def _is_image(element: object) -> bool:
    return isinstance(element, cl.Image) or str(getattr(element, "mime", "") or "").startswith("image/")


async def _own_agent(agent: AgentLoop, ready: asyncio.Event, stop: asyncio.Event) -> None:
    """Open the agent's MCP connection and close it in this same task when the chat ends."""
    try:
        async with agent:
            ready.set()
            await stop.wait()
    except Exception:
        logger.exception("agent loop failed to start or stop")
    finally:
        ready.set()   # never leave on_chat_start waiting


@cl.on_chat_start
async def on_chat_start() -> None:
    agent = AgentLoop()
    ready, stop = asyncio.Event(), asyncio.Event()
    owner = asyncio.create_task(_own_agent(agent, ready, stop))
    await ready.wait()
    if owner.done():   # could not start (e.g. the MCP server crashed)
        await cl.Message(content=ERROR_REPLY).send()
        return
    cl.user_session.set("agent_loop", agent)
    cl.user_session.set("agent_owner", (owner, stop))


@cl.on_chat_end
async def on_chat_end() -> None:
    owned = cl.user_session.get("agent_owner")
    if owned:
        owner, stop = owned
        stop.set()
        await owner


@cl.on_message
async def on_message(message: cl.Message) -> None:
    agent: AgentLoop | None = cl.user_session.get("agent_loop")
    if agent is None:
        await cl.Message(content=ERROR_REPLY).send()
        return

    image_id = None
    for element in message.elements or []:
        if _is_image(element):
            try:
                image_id = save_upload(element)
            except ValueError:
                logger.warning("unreadable upload %r", getattr(element, "name", None), exc_info=True)
                await cl.Message(content=BAD_IMAGE_REPLY).send()
                return
            break   # one photo per message

    text = message.content.strip() or (DEFAULT_PHOTO_QUESTION if image_id else "")
    if not text:
        return
    actions: list[cl.Action] = []
    try:
        async with cl.Step(name="Thinking", type="run"):   # shows a loading state until the turn is done
            reply = await agent.run_turn(text, image_id=image_id)
        card = await _breed_card(agent)
        if card:
            reply = f"{card}\n\n{reply}"
        if any(tool == "suggest_names" for tool, _ in agent.turn_results):   # end of the journey
            actions.append(cl.Action(name=START_OVER_ACTION, payload={}, label="Start over"))
    except openai.APIConnectionError:
        logger.warning("LM Studio is not reachable", exc_info=True)
        reply = LM_STUDIO_DOWN_REPLY
    except Exception:
        logger.exception("run_turn failed")
        reply = ERROR_REPLY
    await cl.Message(content=reply, actions=actions).send()


@cl.action_callback(START_OVER_ACTION)
async def on_start_over(action: cl.Action) -> None:
    """Reset the conversation (state, history, photos) but keep the MCP connection open."""
    agent: AgentLoop | None = cl.user_session.get("agent_loop")
    if agent is not None:
        agent.reset()
    await action.remove()
    await cl.Message(content=START_OVER_REPLY).send()


# --- Breed card ----------------------------------------------------------------------------------
def format_breed_card(breed: str, confidence: float, traits: dict | None) -> str:
    """Markdown card: breed name, confidence and the AKC trait scores as a bullet list."""
    lines = [f"### {breed}", f"Confidence: **{confidence:.0%}**"]
    if traits:
        for key, label in _TRAIT_LABELS:
            if traits.get(key) is not None:
                lines.append(f"- {label}: {traits[key]}/5")
        height = _range(traits.get("height_cm_min"), traits.get("height_cm_max"), "cm")
        weight = _range(traits.get("weight_kg_min"), traits.get("weight_kg_max"), "kg")
        if height:
            lines.append(f"- Height: {height}")
        if weight:
            lines.append(f"- Weight: {weight}")
    return "\n".join(lines)


def _range(low: float | None, high: float | None, unit: str) -> str | None:
    if low is None or high is None:
        return None
    return f"{low:g} {unit}" if low == high else f"{low:g}-{high:g} {unit}"


async def _breed_card(agent: AgentLoop) -> str | None:
    """The card for a confident dog breed identified in this turn, else None.
    Traits come from this turn's get_breed_traits call, or one extra lookup (display only)."""
    identified = next((data for tool, data in agent.turn_results if tool == "identify_breed"), None)
    if not identified or identified.get("decision") != "confident" or identified.get("kind") != "breed":
        return None
    top = identified["top3"][0]
    traits = next((data for tool, data in agent.turn_results
                   if tool == "get_breed_traits" and data.get("status") == "found"), None)
    if traits is None:
        try:
            result = await agent.session.call_tool("get_breed_traits", {"breed": top["breed"]})
            traits = result.structuredContent if not result.isError else None
        except Exception:   # the card is a bonus: never fail the turn for it
            logger.warning("could not load traits for the breed card", exc_info=True)
    found = traits.get("traits") if traits and traits.get("status") == "found" else None
    return format_breed_card(top["breed"], top["confidence"], found)
