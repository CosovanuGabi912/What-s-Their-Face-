# Vision experiments (issue #20)

Every number below is read from the result files in this folder (`exp_4_*.json`, `exp_5_*.json`) by `python eval/experiments/exp_vision.py --summary`. `tests/test_exp_vision.py` fails when the tables and the files disagree. Commands: the top of `eval/experiments/exp_vision.py`.

## Experiment 4: breed classifiers

Models: ConvNeXt-Tiny (the one `identify_breed` uses), EfficientNet-B0 and ViT-B/16, fine-tuned with the same recipe (same data, validation split, 20 epochs, learning rate); CLIP ViT-B/32 (LAION-2B) zero-shot with breed names as prompts. Each model has its own temperature and its own two thresholds, chosen on the validation split by trial and error so that 95% of the confident answers are correct (no F1, never on golden Part A).

"Part A" is the 100 golden photos, "External" the 120 Wikimedia photos (`eval/external_photos/`), "Both" the two together.

| Model | Part A top-1 | Part A top-3 | Part A not sure | External top-1 | External top-3 | Both top-1 | Both top-3 | Both not sure | ms per photo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| convnext_tiny | 88.0% | 99.0% | 13.0% | 69.2% | 91.7% | 77.7% | 95.0% | 25.0% | 12 |
| efficientnet_b0 | 81.0% | 96.0% | 38.0% | 65.8% | 90.8% | 72.7% | 93.2% | 50.0% | 21 |
| vit_b_16 | 86.0% | 95.0% | 31.0% | 67.5% | 83.3% | 75.9% | 88.6% | 42.3% | 16 |
| clip_zero_shot | 56.0% | 90.0% | 93.0% | 66.7% | 93.3% | 61.8% | 91.8% | 88.2% | 22 |

Thresholds and how far they can be trusted ("wrong flagged": wrong guesses that were not marked confident):

| Model | Temperature | Confident >= | Top-2 >= | Part A confident correct | Part A wrong flagged | External confident correct | External wrong flagged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| convnext_tiny | 0.79 | 0.82 | 0.40 | 94.2% | 58.3% | 84.6% | 67.6% |
| efficientnet_b0 | 0.70 | 0.84 | 0.40 | 91.9% | 73.7% | 85.4% | 82.9% |
| vit_b_16 | 0.80 | 0.92 | 0.40 | 95.7% | 78.6% | 87.9% | 82.0% |
| clip_zero_shot | 1.11 | 0.95 | 0.25 | 100.0% | 100.0% | 100.0% | 100.0% |

**Choice: keep ConvNeXt-Tiny.**
- Best top-1 on Part A (88%) and on the external photos (69%), best top-3 on Part A (99%), and 12 ms per photo.
- ViT-B/16 is close: 2 points lower on Part A, 16 ms. Its best epoch was the last one (20), so with more epochs it could still improve; the recipe is fixed here, so this was not explored.
- EfficientNet-B0 is 4 M parameters instead of 28 M but not faster here, and 7 points lower on Part A.
- CLIP is far behind on Part A (56%). It was right every time it was confident, but it is confident on only 7% of Part A and 16% of the external photos, so it is useful only as a baseline without training.
- The differences between the first three on 100 and 120 photos are small compared with the noise: with 100 photos, 88% has a 95% interval of about 80-93%.

**Outside Stanford Dogs the confident answers are less reliable.** ConvNeXt-Tiny was tuned for 95% correct when confident. On Part A it is 94%, on the external photos only 85% (they have 120 photos, so roughly 75-92%). Expect about one in seven confident answers to be wrong on photos from the internet. A better threshold would need calibration photos from outside Stanford Dogs.

## Leakage check

Stanford Dogs is made of ImageNet photos and the backbones are pre-trained on ImageNet, so the Stanford test accuracy can look better than it really is. The external photos were taken in 2012 or later and cannot be in ImageNet. The fair comparison is with the Stanford test photos of the same six breeds.

| Model | External top-1 | Stanford test top-1, same breeds | Difference | Stanford test top-1, 120 breeds |
| --- | --- | --- | --- | --- |
| convnext_tiny | 69.2% | 82.4% | -13.2 points | 90.6% |
| efficientnet_b0 | 65.8% | 71.6% | -5.8 points | 84.0% |
| vit_b_16 | 67.5% | 80.0% | -12.5 points | 88.2% |
| clip_zero_shot | 66.7% | 68.8% | -2.2 points | 66.0% |

Top-1 per breed:

| Model | Alaskan Malamute: external / Stanford | Beagle: external / Stanford | Border Collie: external / Stanford | Golden Retriever: external / Stanford | Pug: external / Stanford | Siberian Husky: external / Stanford |
| --- | --- | --- | --- | --- | --- | --- |
| convnext_tiny | 65.0% / 78.2% | 75.0% / 91.6% | 45.0% / 66.0% | 90.0% / 98.0% | 100.0% / 99.0% | 40.0% / 58.7% |
| efficientnet_b0 | 80.0% / 69.2% | 65.0% / 70.5% | 50.0% / 82.0% | 90.0% / 92.0% | 90.0% / 92.0% | 20.0% / 35.9% |
| vit_b_16 | 65.0% / 75.6% | 70.0% / 83.2% | 55.0% / 74.0% | 70.0% / 94.0% | 90.0% / 95.0% | 55.0% / 59.8% |
| clip_zero_shot | 45.0% / 43.6% | 65.0% / 79.0% | 70.0% / 80.0% | 70.0% / 82.0% | 100.0% / 92.0% | 50.0% / 41.3% |

What this shows:
- The fine-tuned models lose 6-13 points from Stanford test to the external photos on the same breeds. ConvNeXt-Tiny loses 13 points: 82% -> 69%.
- CLIP, which was never fine-tuned on Stanford Dogs, loses only 2 points. So the photos are not simply much harder.
- The gap therefore points to a Stanford-specific advantage of the trained models, part of which may be ImageNet leakage. **The test cannot separate leakage from the different style of the photos and labels:** the external labels come from Commons categories, and Siberian Husky, Alaskan Malamute and Border Collie have look-alikes (Eskimo Dog, Malamute, Kelpie, Shetland Sheepdog) that drive most of the errors.
- 20 photos per breed: one photo is 5 points. A per-breed difference of 10 points is within the noise; only the overall direction is meaningful.
- **Consequence for the report:** quote the Stanford numbers together with this check. On these six breeds, which include a hard pair, ConvNeXt-Tiny has 69% top-1 / 92% top-3 on the external photos against 82% / 99% on the Stanford test photos of the same breeds. The 90.6% for all 120 breeds cannot be expected on photos from the internet.

## Experiment 5: pet descriptions

Variants: Qwen2.5-VL-3B (Q4_K_M), SmolVLM2-2.2B (Q4_K_M), and classifier + colour heuristic (`identify_breed` + `utils/colour_heuristic.py` + AKC weight, no vision model). Each describes the 50 golden Part E photos; `suggest_names` turns the description into 5 names, saved in `eval/name_outputs_<variant>.jsonl` for the blind rating of #22. The rating column is empty until #22.

| Variant | Average name rating (#22) | Median seconds | Average seconds | Fallback | Says dog | Items with names | Different names | Real name in top 5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen25_vl_3b | - | 0.73 | 0.80 | 0.0% | 98.0% | 100.0% | 128 | 2.0% |
| smolvlm | - | 1.65 | 2.08 | 0.0% | 100.0% | 100.0% | 113 | 2.0% |
| classifier_heuristic | - | 0.06 | 0.06 | 0.0% | 100.0% | 100.0% | 54 | 0.0% |

- **Qwen2.5-VL-3B** always gave valid JSON and gave the most varied descriptions (50 different ones for 50 photos). 0.7 s per photo on an RTX 5050 Laptop GPU. It called 1 of the 50 dogs a cat.
- **SmolVLM2-2.2B** also gave a usable answer for all 50 photos and called every one a dog. Its descriptions are shorter and repeat more (45 different ones for 50 photos, e.g. "a small tan dog"), and it suggested 113 different names against Qwen's 128.
- **The times of SmolVLM2 cannot be compared with the other two:** it ran on an Apple M2 laptop with 8 GB of memory, the others on the RTX 5050 Laptop GPU. Run all three on the same machine before drawing a conclusion about speed.
- **The smaller SmolVLM-500M (Q8_0) is not usable with this prompt.** It was tried first: it copies the template text ("one sentence max 20 words") or answers with a few words, so 50 of 50 replies became the fallback and no names could be suggested. `parse_description` now rejects that copied text, so a weak model cannot pass it off as a description.
- **The heuristic** is 10 times faster and never fails, but it only knows the breed and one colour; its 54 different names for 50 dogs come from very similar descriptions. It stays the fallback plan (milestone2: "use the colour heuristic instead of the VLM").
- The classifier heuristic names the breed only when `identify_breed` is confident.

**Two limits of the golden data that the team should decide on before #22:**
- **The 50 Part E photos are not the photos of the listings.** They are 50 Stanford Dogs test photos of Chihuahuas (checked by SHA-256), while the descriptions, real names and listing IDs are PetFinder dogs, some of them "medium black" or "large". So the real-name rate (0-2%) means nothing for this experiment, and the sizes, colours and names of a photo cannot be compared with its listing. The descriptions of the variants can still be rated as text, but a rater who sees only the names cannot judge whether they fit the dog of the photo.
- **The E photos are only Chihuahuas**, so the size and colour of the variants could not be checked against varied dogs.

`python eval/experiments/exp_vision.py --experiment 5 --model <variant>` can be rerun when the photos are replaced.

## Frozen for the code freeze (#23)

The vision settings that the final golden run and the demo use. Part B changes none of them after Week 12; `config_frozen.json` copies them.

| Setting | Value | Where it is set |
| --- | --- | --- |
| Breed classifier | `convnext_tiny` (Experiment 4) | `mcp_server/tools/breed_id.py` |
| Checkpoint | `convnext_tiny_stanford120.pt`, SHA-256 `f41aada229c43e85baba7583efdd8badf4a6669f5eef013b236f11b6e61f6688` | `scripts/download_classifier.py` (GitHub Release `breed-classifier-v1`) |
| Temperature | 0.7888 | `models/breed_classifier/temperature.json` |
| Confident threshold | 0.82 | `models/breed_classifier/threshold.json` (`confidence_threshold`) |
| Top-2 threshold | 0.40 | `models/breed_classifier/threshold.json` (`top2_threshold`) |
| Pet description | Qwen2.5-VL-3B-Instruct Q4_K_M, loaded as `qwen2.5-vl-3b` (Experiment 5) | `config.VISION_MODEL_ID`, `docs/setup.md` |
| When the VLM fails | `describe_pet` returns its fallback without a species, and the agent asks the user for species, colour and size (#47). The colour heuristic is only an Experiment 5 variant, not wired into the app | `mcp_server/tools/breed_id.py`, `agent/loop.py` |

The VLM is kept on the measured numbers above (valid JSON for 50 of 50 photos, the most varied descriptions). If the blind rating of #22 puts SmolVLM2-2.2B clearly ahead, that is a decision for the team before the freeze, not after.
