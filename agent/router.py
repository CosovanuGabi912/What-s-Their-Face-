"""Rule-based tool choice, the baseline that experiment 7 compares with the SLM's own tool calls (issue #21).

route() picks the next tool from keywords, the photo and the conversation state; route_arguments() fills its
arguments. AgentLoop(tool_mode="router") runs the tools they return, and the SLM only writes the reply.
The app does not use this: its SLM picks the tools (tool_mode="slm").
"""

from __future__ import annotations

import re
from typing import Any

from agent.guards import mentions_dogs
from agent.state import ConversationState, extract_answers
from config import PET_COLOURS

ANSWER_DIRECTLY = "answer_directly"

_NAMES_RE = re.compile(r"\bnames?\b|\bcall (it|him|her|them)\b")
_MORE_NAMES_RE = re.compile(r"\b(unusual|unique|rarer|other (ideas|suggestions)|more (ideas|suggestions))\b")
_RECOMMEND_RE = re.compile(r"\b(recommend|suits?|best for (me|us)|(which|what) (dog )?breeds\b)")
_DESCRIBE_RE = re.compile(r"\b(describe|look like)\b")
_TRAITS_RE = re.compile(r"\b(how (big|tall|heavy)|weigh|weight|height|scores?)\b")
_QUESTION_RE = re.compile(r"\?|^\s*(what|which|how|why|does|do|is|are|can|tell me)\b")
_CAT_RE = re.compile(r"\b(cats?|kittens?|kitty)\b")


def route(message: str, image_id: str | None, state: ConversationState) -> str:
    """The next tool for this message, or ANSWER_DIRECTLY.

    Called again after each tool with the updated state. image_id is the photo sent with the message and not
    looked at yet: once a photo tool has run, the caller passes None.
    """
    text = message.casefold()
    if image_id:
        return "describe_pet" if _DESCRIBE_RE.search(text) and "breed" not in text else "identify_breed"
    if _NAMES_RE.search(text) or (state.recommended_breeds and _MORE_NAMES_RE.search(text)):
        return "suggest_names"
    asks_for_breeds = _RECOMMEND_RE.search(text) or (extract_answers(message) and not state.recommended_breeds)
    if asks_for_breeds:   # with answers missing, the SLM asks for them
        return ANSWER_DIRECTLY if state.missing_answers() else "recommend_breeds"
    breed = state.chosen_breed or state.current_breed
    if breed and _TRAITS_RE.search(text):
        return "get_breed_traits"
    if _QUESTION_RE.search(text) and (breed or mentions_dogs(message)):
        return "search_knowledge"
    return ANSWER_DIRECTLY


def route_arguments(tool: str, message: str, image_id: str | None, state: ConversationState) -> dict[str, Any]:
    """Arguments for the tool route() picked. AgentLoop adds the breed filter and the rejected names."""
    if tool in ("identify_breed", "describe_pet"):
        return {"image_id": image_id}
    if tool == "search_knowledge":
        return {"query": message}
    if tool == "get_breed_traits":
        return {"breed": state.chosen_breed or state.current_breed}
    if tool == "recommend_breeds":
        return dict(state.questionnaire)
    if tool == "suggest_names":
        text = message.casefold().replace("grey", "gray")
        colour = next((c for c in PET_COLOURS if re.search(rf"\b{c}\b", text)), None)
        return {"species": "cat" if _CAT_RE.search(text) else "dog", "colour": colour,
                "description": state.pet_description or message}
    raise ValueError(f"no arguments for {tool!r}")
