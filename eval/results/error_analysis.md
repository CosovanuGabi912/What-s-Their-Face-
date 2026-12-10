# Error analysis (issue #23)

For each golden part: the worst failures, their root cause, and the fix applied before the code freeze (or why not). Each part is written by its owner; this file starts with Part A.

## Part A: breed identification (Part B, vision)

Source: `eval/results_A_week8.json`, ConvNeXt-Tiny with temperature 0.79 and thresholds 0.82 / 0.40 (`models/breed_classifier/`). 12 of the 100 photos have the wrong top-1 breed; 11 of the 12 still have the right breed in the top 3. Ordered from worst (wrong and confident, so the user is told a wrong breed as fact) to mildest (wrong but flagged).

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

## Part D: fit profiles

Source: `eval/results_D_week8.json` (#30). No failures: 20 of 20 profiles have only acceptable breeds in the top 3, with the candidate pool of data `484a4e2`.

- Found while building Part D, not yet fixed (owner: Part C): the AKC table stores 0.0 for an unknown maximum weight (Cane Corso, Australian Kelpie, Spinone Italiano). `traits.py` reads it as 0 kg, so Cane Corso, a 40-50 kg breed, passes the flat filter. No Part D item shows it today; the stricter Part D score of #30 would now fail it.

## Parts B, C, E and F

To be filled by their owners after the final golden run (`eval/run_eval.py --all`).
