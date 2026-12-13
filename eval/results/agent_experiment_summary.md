# Agent experiments (issue #21)

Every table below is read from the result files in this folder (`exp_6_*.json`, `exp_7_*.json`, `exp_8_*.json`) by `python eval/experiments/exp_agent.py --summary`. `tests/test_exp_agent.py` fails when the tables and the files disagree. Commands and the exact definition of each metric: the top of `eval/experiments/exp_agent.py`.

## Final choice

| What | Choice | Why |
| --- | --- | --- |
| SLM | **Qwen3-4B** | The only one of the four that both calls the tools and answers: 70% useful journeys, the next one 10% |
| Who picks the tool | **The SLM** (`tool_mode="slm"`) | A judgement, not a win: both complete 70%. The SLM called `recommend_breeds` in 10 of 10 journeys, the rules in 7. The rules are more than twice as fast |
| Tool descriptions | **With an example call** (`desc_format="example"`) | No measurable difference, so the existing format stays |

These are the defaults the agent already had, so no setting changes. The choice of SLM is clear. The other two are not proven by numbers: the variants are too close for 10 journeys, and by the metric of the issue the rules win (70% to 0%, explained in Experiment 7).

## Setup

- 10 golden Part F journeys (32 turns), played through the real agent loop and MCP server. Experiment 6 also asks the 15 Part C questions.
- **The tools are the stubs.** Every variant gets the same fixed tool results and only the SLM is in memory. The numbers say which tools the SLM calls and whether it answers, not whether the final answer is correct.
- All models at Q4_K_M in LM Studio, context 8192, one at a time, on a MacBook Air M2 with 8 GB. The seconds are only comparable with each other.
- **The journeys were played with a changed golden file.** The users in Part F ask for a recommendation without giving all six questionnaire answers, and then the agent has to ask for the rest instead of calling `recommend_breeds`. The missing answers were added to the second message of F_001-F_010 for these runs only. That change is not in the repository, so `golden_sha256` in the result files differs from the committed file, and a run with the committed golden gives other numbers. With the committed messages the rules never reach `recommend_breeds` (checked for all 10), so they would complete 0 of 10.
- The added answers are worded like "we can walk 60 minutes a day, we have no allergies", which the rules mostly recognise. That favours the rules.

How to read the columns:
- **Journeys completed** is the metric of the issue: all the expected tools, in order. The golden journeys expect `search_knowledge` after "What breed is this dog?", although the user asks for no facts. Qwen answers with the breed and stops, so it gets 0% here. **Completed, search optional** leaves that call out.
- **Wrong tool calls** counts the calls that ran. `describe_pet` is not counted as wrong where `suggest_names` is expected, because the prompt tells the SLM to look at the photo first. **Invalid** means an unknown tool or bad arguments. Requests that the agent loop refuses because of its own limits are in neither column.
- **Useful journeys** are complete (search optional) and have an answer in every turn, not a refusal or "I don't know". It does not mean that everything in the answer is true.
- **Seconds** are the mean over the journeys that were not cut off by an error.
- "Search optional" was added after a trial run with another model, "Turns answered" and "Useful journeys" after seeing the first results of Experiment 6, because a model that calls every tool and then refuses to answer scored 100%. The choice of SLM depends on these added metrics: by the metric of the issue alone, Llama would win.

## Experiment 6: which SLM

| Variant | Journeys completed | Completed, search optional | Turns answered | Useful journeys | First tool correct | Wrong tool calls | Invalid tool calls | Correct declines | Correct declines, SLM only | Seconds per journey |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3-4b | 0.0% | 70.0% | 93.8% | 70.0% | 87.5% | 0.0% | 0.0% | 80.0% | 50.0% | 245 |
| llama-3.2-3b | 100.0% | 100.0% | 0.0% | 0.0% | 84.4% | 24.7% | 0.0% | 86.7% | 66.7% | 59 |
| phi-4-mini | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | - | - | 93.3% | 83.3% | 6 |
| qwen3-1.7b | 0.0% | 30.0% | 81.2% | 10.0% | 62.5% | 3.0% | 0.0% | 80.0% | 50.0% | 92 |

- **Qwen3-4B** picks no wrong tools. Its misses: it invented new names without calling `suggest_names` (F_005), asked for more details instead of suggesting names (F_010), and F_007 did not finish (see "Runs that were cut off"). It is the slowest, at about 4 minutes per journey on this laptop.
- **Llama-3.2-3B** calls every expected tool, plus many that are not needed (25% of the 77 calls that ran; the agent loop refused at least 21 more), and then refuses: "that's outside what I can help with" in 31 of 32 turns. Unusable with the current prompt.
- **Phi-4-mini** writes its tool calls as plain text in all 32 turns, so no tool ever runs. This is with the chat template that LM Studio uses for this GGUF; another template might behave differently.
- **Qwen3-1.7B** is more than 2.5 times faster than the 4B, but often skips `identify_breed` and names a breed it got from a search.
- **Declines:** the vet and scope guards answer 9 of the 15 questions before the SLM is asked, so only 6 questions tell the models apart ("SLM only"). There Qwen gets 3 of 6, Llama 4 and Phi 5. Llama and Phi refuse or fail on nearly everything, so this is no advantage. The weak declines of Qwen are still a real weakness.
- Llama and Phi were also tried with the short descriptions (`exp_8_short_llama-3.2-3b.json`, `exp_8_short_phi-4-mini.json`): Llama answered 0% of the turns and Phi 9%, with no useful journey, so the long descriptions are not the reason they fail.

## Experiment 7: the SLM or rules pick the tools

Qwen3-4B in both. With the rules (`agent/router.py`) the code calls the tools and the SLM only writes the answer.

| Variant | Journeys completed | Completed, search optional | Turns answered | Useful journeys | First tool correct | Wrong tool calls | Invalid tool calls | Seconds per journey |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| slm | 0.0% | 70.0% | 100.0% | 70.0% | 90.6% | 0.0% | 0.0% | 257 |
| router | 70.0% | 70.0% | 93.8% | 60.0% | 90.6% | 0.0% | 0.0% | 108 |

- **By the metric of the issue the rules win, 70% to 0%.** The whole difference is `search_knowledge` after a photo, which the rules always call. Without it both complete 7 of 10. The rules have one useful journey less because in F_008 the tool ran but the reply was "I don't know".
- **The score of the rules is optimistic:** they were written after reading the golden journeys.
- **They fail in different places.** The rules miss the recommendation in F_007, F_009 and F_010, because the regular expressions did not recognise one or two of the answers; the SLM called `recommend_breeds` in all 10 (the result files have the tool names, not the arguments). The SLM misses the names: in F_005 it called no tool, in F_006 and F_010 it asked for details first. The rules called `suggest_names` in all 10.
- **Both invent things.** With the rules, the SLM recommended breeds from its own memory in F_009 and F_010, where no tool ran. When the SLM picks the tools, it made up names in F_005, and in F_002 it called the tool but then listed names that are not in the result (Zinnia, Saffron, Niko, Lila) with "1 listing" each. With the rules it also added names of its own in F_002 and F_005. F_002 still counts as useful, so the useful rate is too kind to both.
- **Why the SLM stays:** a breed recommended without the tool is worse than an invented name, and the rules only understand wording that somebody thought of. They already missed 3 of 10 messages: two because of the original golden wording ("House with a yard, family with children"), one because of an answer added for this test. This is a judgement about the product; the numbers alone would also allow the rules.
- The rules are more than twice as fast, because the SLM normally writes one answer per turn and does not choose tools. If the demo laptop is too slow, `tool_mode="router"` is an alternative, with two things to fix first: it must ask for missing answers itself, and some questions are sent to the wrong place ("What is the name of this breed?" goes to `suggest_names`, "How much food do you recommend for my Beagle?" gets no search).

## Experiment 8: short descriptions or an example call

Qwen3-4B in both, the SLM picks the tools.

| Variant | Journeys completed | Completed, search optional | Turns answered | Useful journeys | First tool correct | Wrong tool calls | Invalid tool calls | Seconds per journey |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| example | 0.0% | 80.0% | 100.0% | 80.0% | 93.8% | 0.0% | 0.0% | 264 |
| short | 0.0% | 90.0% | 96.9% | 80.0% | 96.9% | 0.0% | 0.0% | 217 |

- **The metric of the issue, wrong tool calls, is 0% for both**, so it cannot separate them. Counting `describe_pet` as wrong gives 3 of 33 calls with the example and 1 of 32 with the short format, too few to mean anything. Useful journeys are equal too.
- The short format was faster (217 s against 264 s, and 245-257 s for the same settings in Experiments 6 and 7). That is one run, so it is a hint, not a result. It is worth another look if speed matters.

## How much the numbers can be trusted

- **One journey is 10 points.** The same settings (Qwen3-4B, SLM, example call) were run three times, as `exp_6_qwen3-4b`, `exp_7_slm` and `exp_8_example`: 70%, 70% and 80% useful journeys. A difference of one journey means nothing.
- The temperature is 0, so these repeats give mostly the same replies. They show that a run can be repeated, not how the results would change with other users or other wording. That uncertainty is probably larger and was not measured.
- For useful journeys, only the gap between Qwen3-4B and the other models is clearly larger than one journey.
- Every other variant was run once.

### Runs that were cut off

- In the first runs LM Studio stopped 6 Qwen3-4B journeys with an error 400. Its log and the system log (not in the repository) show that macOS killed the model for lack of memory, 5 times in total: 3 journeys in `exp_8_example`, 1 each in `exp_8_short`, `exp_7_slm` and `exp_6_qwen3-4b`. This says nothing about the variant, so exactly those journeys were played again (`--rerun-failed`), whatever their score. The first attempts are in `replaced_journeys` in the files.
- Five of the six then finished. F_007 in `exp_6_qwen3-4b` was cut off again, this time with "Model unloaded by user or API request" in the log, not for lack of memory. It stays a failed journey, so Qwen3-4B could be one journey better in Experiment 6, not worse.
- After a kill LM Studio loaded the model again by itself, with the same context but 4 parallel slots instead of 1. So F_008-F_010 and Part C in `exp_6_qwen3-4b`, F_005-F_010 in `exp_7_slm`, F_008-F_010 in `exp_8_short` and F_003-F_009 in `exp_8_example` ran with 4 slots; the rules ran with 1 all the time. No effect on scores or times is visible, but the times are not strictly from the same settings.
- The kills matter beyond these tests: Qwen3-4B with context 8192 is at the limit of an 8 GB laptop even with stub tools. The real tools also load models, so the demo needs more memory or a smaller context.
