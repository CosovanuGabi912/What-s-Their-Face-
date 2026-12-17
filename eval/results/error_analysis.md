# Error analysis (issue #23)

For each golden part: the worst failures, their root cause, and the fix applied before the code freeze (or why not). Each part is written by its owner; this file starts with Part A.

## Part A: breed identification (Part B, vision)

Source: `eval/results_A_week8.json`, ConvNeXt-Tiny with temperature 0.79 and thresholds 0.82 / 0.40 (`models/breed_classifier/`). Re-run on 15 December with the code of `main` at `827f7b3` and the current golden file (`golden_sha256` 150ce9b1...): the same top 3 and decision for all 100 photos, so this file is the final Part A result. The old `eval/results_A.json` (stub tools, older golden file) is deleted.

12 of the 100 photos have the wrong top-1 breed; 11 of the 12 still have the right breed in the top 3. Ordered from worst (wrong and confident, so the user is told a wrong breed as fact) to mildest (wrong but flagged).

| # | Item | True breed | Top-1 (confidence) | Decision | Root cause |
|---|---|---|---|---|---|
| 1 | A_060 | Australian Kelpie | Dingo (0.98) | confident | Look-alike: a red, prick-eared Kelpie next to a second dog. Worst case: the agent answers that this is a wild animal and stops |
| 2 | A_014 | English Foxhound | Treeing Walker Coonhound (0.97) | confident | Look-alike tricolour hounds; the classes differ mostly in build |
| 3 | A_042 | Chesapeake Bay Retriever | Labrador Retriever (0.91) | confident | Look-alike: a pale Chesapeake with a short coat looks like a yellow Labrador |
| 4 | A_031 | Standard Schnauzer | Giant Schnauzer (0.89) | confident | Size-only pair: a head close-up cannot show size, the one difference between the classes |
| 5 | A_013 | English Foxhound | Treeing Walker Coonhound (0.86) | confident | Same pair as A_014 |
| 6 | A_064 | Collie | Pomeranian, not in the top 3 | top2 | Unusual photo: a mostly white Collie in a Christmas costume, head turned away |
| 7 | A_090 | Poodle (Miniature) | Maltese | top2 | Puppy without the poodle clip; the coat looks like a Maltese |
| 8 | A_088 | Poodle (Toy) | Dandie Dinmont Terrier | top2 | Photo with a drawing-like filter, and a size-only pair (Toy / Miniature Poodle) |
| 9 | A_087 | Poodle (Toy) | Poodle (Miniature) | top2 | Size-only pair |
| 10 | A_080 | Siberian Husky | Eskimo Dog | top2 | Look-alike pair; also the most common confusion on the external photos |
| 11 | A_026 | Wire Fox Terrier | Lakeland Terrier | top2 | Look-alike terriers |
| 12 | A_050 | Gordon Setter | Border Collie | retry | Black-and-tan dog with a long coat, between the two breeds; the label is the dataset's |

Root causes, counted: look-alike breeds 7, size-only pairs 3 (one also filtered), unusual photo 2. None is a pipeline bug: every image was read, preprocessed and scored as intended.

**Outside Stanford Dogs** (`eval/results/exp_4_convnext_tiny.json`, #20): 37 of the 120 external photos are wrong, 12 of them confident. The same pattern repeats: Siberian Husky taken for Eskimo Dog 7 times and for Alaskan Malamute 4 times, Alaskan Malamute for Eskimo Dog 3 times, Beagle for Basset Hound 3 times. Confident answers are right 85% of the time there, against 94% on Part A.

### Fixes

- **Applied: none to the classifier before the freeze.** Retraining or changing thresholds now would invalidate the experiment results of #20, and the thresholds were chosen on the validation split, never on Part A.
- **Recommended for the agent, not applied (owner: Part C, #23):** when `identify_breed` says "wild canid" but its second breed is a dog breed, mention that second breed instead of ending with "not a pet dog breed". On the validation split, 1 of 58 confident wild-canid answers was a dog (an Australian Kelpie at 0.88). Raising the wild-canid threshold instead would need 0.98 to fix A_060 and would then miss 20 of the 55 wild canids it catches today.
- **Recommended for the report (#24):** quote accuracy together with the confusable pairs: 10 of the 12 errors are look-alike or size-only pairs, and 11 of the 12 have the right breed in the top 3.

## Part E photos: what the vision tools see (Part B, vision)

Golden Part E scores `suggest_names` on the listing descriptions, so its score does not use the photos. The vision tools were checked on the 50 photos separately. All 50 are Stanford Dogs test photos of Chihuahuas (see `vision_experiment_summary.md`), never used for training.

- `identify_breed`, run on 15 December with the same code and settings as Part A: Chihuahua is the top-1 breed for 43 of the 50 photos and in the top 3 for all 50. 41 answers are confident and 38 of those are right (93%, close to the 94% on Part A). 4 of the 7 wrong answers are flagged.
- `describe_pet` with Qwen2.5-VL-3B: `eval/name_outputs_qwen25_vl_3b.jsonl`, the Experiment 5 run of #20.

Ordered from worst to mildest:

| # | Item | Tool | What it said | Decision | Root cause |
|---|---|---|---|---|---|
| 1 | E_045 | `describe_pet` | "A small white kitten", species `cat` | - | Long-coated white Chihuahua with its face behind a paw and pointed ears. The user gets cat names for a dog. The classifier is unsure on this photo too (Pomeranian 0.45) |
| 2 | E_017 | `identify_breed` | Manchester Terrier (Toy) (0.96) | confident | Look-alike: smooth tan-and-white coat and large ears; flash red-eye. Chihuahua is second |
| 3 | E_033 | `identify_breed` | Labrador Retriever (0.84) | confident | A very young puppy, cream and white with blue eyes: it has no breed features yet, and the dataset label is doubtful |
| 4 | E_021 | `identify_breed` | Manchester Terrier (Toy) (0.83) | confident | Two dogs in the photo; the tools assume one pet. `describe_pet` correctly says "two small dogs" |
| 5 | E_042 | `identify_breed` | Manchester Terrier (Toy) (0.60) | top2 | Look-alike: black-and-white smooth coat, body covered by a sweater |
| 6 | E_022 | `identify_breed` | Manchester Terrier (Toy) (0.49) | top2 | Same look-alike pair; Chihuahua is a close second (0.44) |
| 7 | E_045 | `identify_breed` | Pomeranian (0.45) | top2 | Same photo as #1: long white coat, face hidden. Chihuahua is third |
| 8 | E_047 | `identify_breed` | Border Terrier (0.22) | retry | Small dog far away in a 300x225 photo on a patterned bed; asking for a clearer photo is the right answer |
| 9 | E_008, E_017, E_034, E_039, E_049 | `describe_pet` | no `main_colour`, although the description says "brown and white" or "black and white" | - | The reply had no single colour from the 7 PetFinder colours, and `parse_description` keeps an unknown colour empty, as designed. `suggest_names` then works without a colour |
| 10 | E_049 | `describe_pet` | size `medium` for "a small black and white dog" | - | The VLM's size field disagrees with its own sentence |

Root causes, counted: of the 7 classifier errors, look-alike breeds 3 (all Chihuahua vs Toy Manchester Terrier) and unusual photo 4 (puppy, two dogs, hidden face, far away); the VLM gave 3 kinds of wrong answer (species, colour, size). None is a pipeline bug.

### Fixes

- **Applied: none before the freeze.** The same reasons as for Part A; changing the VLM prompt would also invalidate Experiment 5 and the ratings of #22.
- **Recommended for the report (#24):** a photo with two dogs or a very young puppy gives a confident wrong breed (2 of the 3 confident errors here). The app says nothing about this to the user today.

## Part D: fit profiles

Source: `eval/results_D_week8.json` (#30). No failures: 20 of 20 profiles have only acceptable breeds in the top 3, with the candidate pool of data `484a4e2`.

- Found while building Part D: the AKC table stores 0.0 for an unknown maximum weight (Cane Corso, Australian Kelpie, Spinone Italiano), and `traits.py` read it as 0 kg, so Cane Corso, a 40-50 kg breed, passed the flat filter. **Fixed in #50** (a 0.0 height or weight is now unknown). Re-run on 15 December with the code of `main` at `827f7b3`: still 20 of 20, with the same top 3 for every profile. The candidate pool is now 254 breeds instead of 255 (Cane Corso is out), and `eval/results_D_week8.json` is updated to that.

## Part B: knowledge search (Part A, data and RAG)

Source: `eval/results_B_week8.json`, section chunks and nomic-embed-text-v1.5, top 3, no breed or section filter (`golden_sha256` 150ce9b1...): hit@1 53.3%, hit@3 83.3% over 60 questions. A miss means the gold chunk (the one the question was written from) is not in the top 3.

10 of the 60 questions miss. The right breed is in the top 3 for all 10. Read by hand, the retrieved chunks still answer 9 of them; only B_001 is answered partly. Ordered from worst to mildest: first by whether the retrieved chunks answer the question, then by how far down the gold chunk is (its rank among all 2877 chunks). Chunk IDs are shown without the leading `kb:`.

| # | Item | Question | Expected chunk (rank) | Retrieved (top 3, best first) | Answered? | Root cause |
|---|---|---|---|---|---|---|
| 1 | B_001 | How much exercise and mental stimulation does an Australian Shepherd need? | `australian-shepherd:exercise:0` (5) | `australian-cattle-dog:exercise:0`, `australian-shepherd:temperament:0`, `australian-shepherd:overview:2` | partly | Similar breed name: the Australian Cattle Dog's exercise chunk ranks first. The Shepherd's temperament chunk says "very active" but not how much; the gold chunk is mostly about dog sports |
| 2 | B_015 | Why can Bloodhounds be challenging to train in basic obedience? | `bloodhound:training:0` (8) | `bloodhound:temperament:0`, `bloodhound:training:1`, `bloodhound:other:4` | yes | Neighbouring section: the temperament chunk says it (strong tracking instinct, wilful). The gold chunk is about training to trail and does not |
| 3 | B_011 | Does the Irish Water Spaniel require regular coat trimming? | `irish-water-spaniel:overview:0` (6) | `irish-water-spaniel:living-environment:0`, `irish-water-spaniel:overview:1`, `irish-terrier:grooming:0` | yes | Neighbouring section: the living environment chunk says scissoring every 6-8 weeks. The gold chunk does not mention trimming |
| 4 | B_039 | How is the energy level and intelligence of a Border Collie characterized? | `border-collie:overview:0` (6) | `border-collie:temperament:0`, `collie:temperament:0`, `border-collie:overview:2` | yes | Neighbouring section: the temperament chunk says "intelligent, energetic". The gold chunk mentions intelligence in one sentence of a long overview |
| 5 | B_054 | What large wild animal was the Great Dane originally bred to hunt? | `great-dane:history:0` (6) | `great-dane:overview:0`, `great-dane:history:2`, `great-dane:overview:1` | yes | Same fact in a shorter chunk: the overview and the TheDogAPI history sentence both name boar |
| 6 | B_058 | Where did the Akita dog breed originate in Japan? | `akita:history:0` (6) | `akita:overview:0`, `akita:history:8`, `akita:history:1` | yes | Same fact in a shorter chunk: "mountains of northern Japan" and "Akita prefecture" |
| 7 | B_017 | What makes German Shepherds suitable for police and military service? | `german-shepherd-dog:training:0` (5) | `german-shepherd-dog:other:0`, `german-shepherd-dog:overview:0`, `german-shepherd-dog:temperament:0` | yes | Neighbouring section: the "Other" chunk is about police and military work; the gold chunk is three sentences under "Training" |
| 8 | B_051 | Who was the founder of the German Shepherd Dog breed? | `german-shepherd-dog:history:0` (5) | `german-shepherd-dog:history:6`, `german-shepherd-dog:overview:0`, `german-shepherd-dog:history:1` | yes | Same fact in a shorter chunk. The long history is also split: `history:0` names von Stephanitz, the founding itself is in `history:1` |
| 9 | B_056 | What quarry were Beagles traditionally developed to hunt in England? | `beagle:history:1` (5) | `beagle:history:5`, `beagle:other:5`, `beagle:overview:0` | yes | Same fact in a shorter chunk: the TheDogAPI history sentence and the overview say hare or rabbit |
| 10 | B_022 | Are Greyhounds quiet and calm indoors? | `greyhound:living-environment:0` (4) | `greyhound:temperament:0`, `greyhound:overview:0`, `greyhound:temperament:1` | yes | Neighbouring section: the temperament chunks say "generally not barkers" and "calm". The gold chunk is about history and leashes |

Root causes, counted: same fact in another, usually shorter, chunk 4 (B_051, B_054, B_056, B_058; B_051 is also split across chunks); right breed, neighbouring section 5 (B_011, B_015, B_017, B_022, B_039); similar breed name 1 (B_001).

What this says about the score:
- **hit@3 counts only the gold chunk.** A profile often states a fact more than once (Wikipedia overview, Wikipedia section, TheDogAPI sentences), so 83.3% is lower than the share of questions whose top 3 holds an answer.
- For B_011, B_015 and B_022 the gold chunk itself does not answer the question, so the retrieval did better than the label.
- The golden file is not changed: relabelling after seeing the results would make the number mean less.

### Fixes

- **Applied: none before the freeze.** Changing the chunking, the embedding or the golden labels now would invalidate Experiments 1 and 2 (#19) and this result.
- **Already in the agent: the breed filter from the photo or chat.** When the model calls `search_knowledge` without a breed, `agent/loop.py` adds the breed the user chose from a recommendation, or the one confidently identified from the photo. The golden run does not use it. With the correct breed as filter (`eval/results_B_week8_breed.json`, best case) hit@3 is 85.0%: it fixes only B_001, because the other 9 misses are already inside the right breed.
- **Recommended for the report (#24):** quote hit@3 together with "the right breed in the top 3 for all 10 misses, and 9 of the 10 still answerable" (the second is a manual reading, not a measured metric).
- **Recommended as future work:** accept every chunk that states the answer as gold; keep the TheDogAPI sentences from repeating what the Wikipedia sections say; retrieve more than 3 chunks and re-rank them. None of these was measured.

## Frozen RAG settings (#23)

The data and retrieval settings that the final golden run and the demo use.

| Setting | Value | Where it is set |
| --- | --- | --- |
| Chunking | Section chunks, one per breed and section, over 250 words split with a 20-word overlap (Experiment 1) | `scripts/ingest.py` (`SECTION_MAX_WORDS`, `SECTION_OVERLAP`) |
| Embedding model | `nomic-embed-text-v1.5` Q4_K_M, loaded as `text-embedding-nomic-embed-text-v1.5`, prefixes `search_document: ` / `search_query: ` (Experiment 2) | `config.EMBED_MODEL_ID`, `config.EMBED_DOC_PREFIX`, `config.EMBED_QUERY_PREFIX`; quantisation in `data/ingestion_manifest.json` |
| Top-k | 3 | `config.SEARCH_TOP_K` |
| Knowledge collection | `knowledge` (2877 chunks, cosine distance) | `KNOWLEDGE_COLLECTION` in `mcp_server/tools/knowledge.py`, stored in `config.CHROMA_KNOWLEDGE_DIR` |
| Data version | `data_484a4e2` | `source_commit` in `data/ingestion_manifest.json` |
| RAG approach | Corrective: if the chunks do not answer, one rewritten search, then "I don't know" | `agent/prompts/system.md` |
| Search limit | 2 per question | `config.MAX_SEARCHES_PER_QUESTION`, enforced in `agent/loop.py` |

The comparison of corrective with basic and agentic RAG is Experiment 3 of #19 (Patri) and is still to come. Until its results are in, corrective is the approach used in the code.

## Parts C, E (names) and F

To be filled by their owners after the final golden run (`python eval/run_eval.py --part all --golden eval/golden.jsonl --output eval/results/final_golden_results.json`).
