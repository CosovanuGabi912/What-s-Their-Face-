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

## Parts B, C, E (names) and F

To be filled by their owners after the final golden run (`python eval/run_eval.py --part all --golden eval/golden.jsonl --output eval/results/final_golden_results.json`).
