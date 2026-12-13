"""Vision experiments on the golden dataset (issue #20). One run = one variant = one result file.

    python eval/experiments/exp_vision.py --experiment 4 --model convnext_tiny
    python eval/experiments/exp_vision.py --experiment 4 --model efficientnet_b0
    python eval/experiments/exp_vision.py --experiment 4 --model vit_b_16
    python eval/experiments/exp_vision.py --experiment 4 --model clip_zero_shot

    python eval/experiments/exp_vision.py --experiment 5 --model qwen25_vl_3b
    python eval/experiments/exp_vision.py --experiment 5 --model smolvlm
    python eval/experiments/exp_vision.py --experiment 5 --model classifier_heuristic

    python eval/experiments/exp_vision.py --summary      # the tables of eval/results/vision_experiment_summary.md

--golden defaults to eval/golden.jsonl, --output to eval/results/exp_<experiment>_<model>.json.

Experiment 4, breed classifiers (utils/backbones.py). Every model is scored on golden Part A, on the external photos
(eval/external_photos/, not in ImageNet) and on both together, with its own temperature and thresholds, chosen on the
validation split (scripts/calibrate_classifier.py --model). The leakage check compares the external photos with the
Stanford test photos of the same breeds (needs data/raw/stanford_dogs).

Experiment 5, pet descriptions. Every variant describes the 50 Part E photos, suggest_names turns the description into
names, and the names go to eval/name_outputs_<model>.jsonl for the blind rating of #22. Needs the team data and LM
Studio with the embedding model; the VLM variants also need their vision model (docs/setup.md). avg_name_rating stays
null until #22.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import config  # noqa: E402
from mcp_server.tools import breed_id  # noqa: E402
from shared.breeds import to_display  # noqa: E402
from shared.schemas import DescribePetOutput, GoldenItem  # noqa: E402
from utils import backbones  # noqa: E402
from utils.colour_heuristic import colour_heuristic  # noqa: E402
from utils.device import get_device  # noqa: E402

RESULTS_DIR = config.EVAL_DIR / "results"
EXTERNAL_DIR = config.EVAL_DIR / "external_photos"
STANFORD_TEST_DIR = config.DATA_DIR / "raw" / "stanford_dogs" / "test"
NAMES_SHOWN = 5

# Experiment 5: LM Studio identifiers of the vision models
VISION_MODELS = {"qwen25_vl_3b": config.VISION_MODEL_ID,
                 "smolvlm": os.getenv("SMOLVLM_MODEL", "smolvlm2-2.2b-instruct")}
HEURISTIC = "classifier_heuristic"
DESCRIPTION_VARIANTS = (*VISION_MODELS, HEURISTIC)
SYSTEM_VERSIONS = {"qwen25_vl_3b": "v_qwen25vl", "smolvlm": "v_smolvlm", HEURISTIC: "v_heuristic"}
SMALL_MAX_KG, MEDIUM_MAX_KG = 10.0, 25.0    # AKC maximum weight -> size, for the heuristic variant


def golden_sha256(path: Path) -> str:
    """Hash with LF line endings, so Windows and macOS checkouts of the same file agree."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_golden(path: Path, part: str) -> list[dict]:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = [item for item in items if item.get("part") == part]
    for item in items:
        GoldenItem.model_validate(item)
    return items


# --- Experiment 4 -----------------------------------------------------------------------------
def decide(top1: float, thresholds: dict) -> str:
    """shared.schemas.breed_decision with the thresholds of this model."""
    if top1 >= thresholds["confidence_threshold"]:
        return "confident"
    return "top2" if top1 >= thresholds["top2_threshold"] else "retry"


def load_calibration(model: str) -> tuple[float, dict]:
    temperature, thresholds = backbones.temperature_path(model), backbones.threshold_path(model)
    for path in (temperature, thresholds):
        if not path.exists():
            sys.exit(f"{path} is missing: run scripts/calibrate_classifier.py --model {model} (see README_TRAINING.md)")
    return (float(json.loads(temperature.read_text(encoding="utf-8"))["temperature"]),
            json.loads(thresholds.read_text(encoding="utf-8")))


def classify(backbone: backbones.Backbone, temperature: float, thresholds: dict,
             photos: Iterable[tuple[str, Path, str]], batch_size: int = 64) -> list[dict]:
    """photos: (id, file, true breed) -> one row per photo with the top 3, the decision and whether it was right."""
    photos, rows = list(photos), []
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(photos), batch_size):
            part = photos[start:start + batch_size]
            batch = torch.stack(list(pool.map(lambda photo: backbone.load_image(photo[1]), part)))
            probabilities = torch.softmax(backbone.logits(batch) / temperature, dim=1)
            values, indices = probabilities.topk(3, dim=1)
            for (photo_id, _, breed), top_values, top_indices in zip(part, values.tolist(), indices.tolist()):
                top3 = [backbone.class_names[index] for index in top_indices]
                rows.append({"id": photo_id, "expected_breed": breed, "top3": top3,
                             "confidence": round(top_values[0], 4), "decision": decide(top_values[0], thresholds),
                             "top1_correct": top3[0] == breed, "top3_correct": breed in top3})
    return rows


def rate(rows: list[dict], test: Callable[[dict], bool]) -> Optional[float]:
    return round(sum(map(test, rows)) / len(rows), 4) if rows else None


def summarise(rows: list[dict]) -> dict:
    confident = [row for row in rows if row["decision"] == "confident"]
    wrong = [row for row in rows if not row["top1_correct"]]
    return {
        "num_images": len(rows),
        "top1_accuracy": rate(rows, lambda row: row["top1_correct"]),
        "top3_accuracy": rate(rows, lambda row: row["top3_correct"]),
        "not_sure_rate": rate(rows, lambda row: row["decision"] != "confident"),
        "retry_rate": rate(rows, lambda row: row["decision"] == "retry"),
        "confident_accuracy": rate(confident, lambda row: row["top1_correct"]),
        "wrong_flagged_rate": rate(wrong, lambda row: row["decision"] != "confident"),
    }


def golden_photos(items: list[dict]) -> list[tuple[str, Path, str]]:
    return [(item["id"], config.EVAL_IMAGES_DIR / item["input"]["image_id"], item["expected"]["breed"]) for item in items]


def external_photos(folder: Path = EXTERNAL_DIR) -> list[tuple[str, Path, str]]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    return [(photo["file"], folder / photo["file"], photo["breed"]) for photo in manifest["photos"]]


def stanford_test_photos(folder: Path = STANFORD_TEST_DIR) -> list[tuple[str, Path, str]]:
    return [(f"{label.name}/{path.name}", path, to_display(label.name))
            for label in sorted(folder.iterdir()) for path in sorted(label.glob("*.jpg"))]


def leakage_check(external: list[dict], stanford: list[dict]) -> dict:
    """Top-1 on photos that cannot be in ImageNet vs the Stanford test photos of the same breeds."""
    breeds = sorted({row["expected_breed"] for row in external})
    same = [row for row in stanford if row["expected_breed"] in breeds]

    def top1(rows: list[dict], breed: str) -> Optional[float]:
        return rate([row for row in rows if row["expected_breed"] == breed], lambda row: row["top1_correct"])

    return {
        "external": summarise(external),
        "stanford_test_same_breeds": summarise(same),
        "stanford_test_all_breeds": summarise(stanford),
        "per_breed_top1": {breed: {"external": top1(external, breed), "stanford_test": top1(stanford, breed)}
                           for breed in breeds},
    }


def milliseconds_per_photo(backbone: backbones.Backbone, photos: list[tuple[str, Path, str]], warm_up: int = 5) -> float:
    """Median time for one photo, reading and preprocessing included, as identify_breed works."""
    times = []
    for _, path, _ in photos[:warm_up] + photos:
        started = time.perf_counter()
        backbone.logits(backbone.load_image(path).unsqueeze(0))
        times.append(time.perf_counter() - started)
    return round(statistics.median(times[warm_up:]) * 1000, 1)


def run_experiment_4(model: str, golden: Path) -> dict:
    device = get_device()
    temperature, thresholds = load_calibration(model)
    backbone = backbones.load_backbone(model, device)
    part_a = golden_photos(load_golden(golden, "A"))
    rows_a = classify(backbone, temperature, thresholds, part_a)
    rows_external = classify(backbone, temperature, thresholds, external_photos())
    combined = summarise(rows_a + rows_external)
    result = {
        "experiment": 4, "variant": model,
        "top1_accuracy": combined["top1_accuracy"], "top3_accuracy": combined["top3_accuracy"],
        "not_sure_rate": combined["not_sure_rate"],
        "ms_per_photo": milliseconds_per_photo(backbone, part_a),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else device.type,
        "golden_sha256": golden_sha256(golden),
        "calibration": {"temperature": temperature,
                        **{key: thresholds[key] for key in ("confidence_threshold", "top2_threshold")}},
        "combined": combined,
        "golden_part_a": summarise(rows_a),
        "external": summarise(rows_external),
    }
    if STANFORD_TEST_DIR.is_dir():
        stanford = classify(backbone, temperature, thresholds, stanford_test_photos())
        result["leakage_check"] = leakage_check(rows_external, stanford)
    else:
        print(f"{STANFORD_TEST_DIR} is missing, so no leakage check: run scripts/download_stanford_dogs.py")
    return {**result, "per_item": rows_a + rows_external}


# --- Experiment 5 -----------------------------------------------------------------------------
def size_from_weight(weight_kg_max: Optional[float]) -> str:
    if weight_kg_max is None:
        return "medium"
    return "small" if weight_kg_max <= SMALL_MAX_KG else "medium" if weight_kg_max <= MEDIUM_MAX_KG else "large"


def describe_with_heuristic(path: Path) -> DescribePetOutput:
    """Variant C: breed classifier + colour heuristic, no vision model. Dogs only, as the MVP."""
    from mcp_server.tools.traits import get_breed_traits

    found = breed_id.identify_file(path)
    colour = colour_heuristic(str(path))
    breed = found.top3[0].breed if found.decision == "confident" and found.kind == "breed" else None
    traits = get_breed_traits(breed).traits if breed else None
    size = size_from_weight(traits.weight_kg_max if traits else None)
    return DescribePetOutput(species="dog", main_colour=colour, size=size,
                             description=f"A {size} {colour} {breed or 'dog'}.")


def describer(variant: str) -> Callable[[Path], DescribePetOutput]:
    if variant == HEURISTIC:
        return describe_with_heuristic
    return lambda path: breed_id.describe_photo(path, VISION_MODELS[variant])


def is_fallback(description: DescribePetOutput) -> bool:
    return description.species is None


def name_row(item: dict, variant: str, description: DescribePetOutput, names: list[str], seconds: float) -> dict:
    """One line of eval/name_outputs_<variant>.jsonl; the first three keys are the columns of #22's rating sheet."""
    return {"item_id": item["id"], "system_version": SYSTEM_VERSIONS[variant], "names_suggested": names,
            "description": description.model_dump(), "describe_seconds": round(seconds, 2)}


def check_vision_model(variant: str) -> None:
    """A missing model would silently turn every description into the fallback."""
    wanted = VISION_MODELS[variant]
    listed = [model.id for model in breed_id._vision_client().models.list().data]
    if wanted not in listed:
        sys.exit(f"LM Studio does not list {wanted!r} (it has {listed}). See docs/setup.md.")


def run_experiment_5(variant: str, golden: Path, names_output: Path) -> dict:
    from mcp_server.tools.names import suggest_names

    if variant in VISION_MODELS:
        check_vision_model(variant)
    items, describe = load_golden(golden, "E"), describer(variant)
    describe(config.EVAL_IMAGES_DIR / items[0]["input"]["image_id"])     # loads the model; not timed

    rows, top1_hits, top5_hits = [], 0, 0
    for item in items:
        started = time.perf_counter()
        description = describe(config.EVAL_IMAGES_DIR / item["input"]["image_id"])
        seconds = time.perf_counter() - started
        # After a failed description the app asks the user, so there is nothing to suggest from
        names = [] if is_fallback(description) else [
            suggestion.name for suggestion in suggest_names(species=description.species, colour=description.main_colour,
                                                            description=description.description).names][:NAMES_SHOWN]
        real = item["expected"]["real_name"].casefold()
        top1_hits += bool(names) and names[0].casefold() == real
        top5_hits += any(name.casefold() == real for name in names)
        rows.append(name_row(item, variant, description, names, seconds))

    names_output.parent.mkdir(parents=True, exist_ok=True)
    names_output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
                            newline="\n")
    seconds, total = [row["describe_seconds"] for row in rows], len(rows)
    answers = [row["description"] for row in rows]
    return {
        "experiment": 5, "variant": variant,
        "avg_name_rating": None,             # from the blind rating of #22
        "avg_seconds": round(statistics.mean(seconds), 2), "median_seconds": round(statistics.median(seconds), 2),
        "golden_sha256": golden_sha256(golden),
        "model_id": VISION_MODELS.get(variant, "identify_breed + colour_heuristic"),
        "num_items": total,
        "fallback_rate": round(sum(answer["species"] is None for answer in answers) / total, 4),
        "species_dog_rate": round(sum(answer["species"] == "dog" for answer in answers) / total, 4),
        "items_with_names_rate": round(sum(bool(row["names_suggested"]) for row in rows) / total, 4),
        "distinct_names": len({name for row in rows for name in row["names_suggested"]}),
        "colours": dict(Counter(str(answer["main_colour"]) for answer in answers).most_common()),
        "sizes": dict(Counter(str(answer["size"]) for answer in answers).most_common()),
        "real_name_in_top_5": round(top5_hits / total, 4), "real_name_top_1": round(top1_hits / total, 4),
        "names_file": names_output.name,
    }


# --- summary ------------------------------------------------------------------------------------
def _percent(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.1%}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def summary_tables(folder: Path = RESULTS_DIR) -> dict[str, str]:
    """The result tables as Markdown, read from the committed result files."""
    def load(experiment: int, model: str) -> dict:
        return json.loads((folder / f"exp_{experiment}_{model}.json").read_text(encoding="utf-8"))

    four = {model: load(4, model) for model in backbones.ALL_BACKBONES}
    five = {variant: load(5, variant) for variant in DESCRIPTION_VARIANTS}
    breeds = list(four["convnext_tiny"]["leakage_check"]["per_breed_top1"])
    return {
        "experiment_4": _table(
            ["Model", "Part A top-1", "Part A top-3", "Part A not sure", "External top-1", "External top-3",
             "Both top-1", "Both top-3", "Both not sure", "ms per photo"],
            [[model, *(_percent(result[group][key]) for group, key in (
                ("golden_part_a", "top1_accuracy"), ("golden_part_a", "top3_accuracy"), ("golden_part_a", "not_sure_rate"),
                ("external", "top1_accuracy"), ("external", "top3_accuracy"),
                ("combined", "top1_accuracy"), ("combined", "top3_accuracy"), ("combined", "not_sure_rate"))),
              f"{result['ms_per_photo']:.0f}"] for model, result in four.items()]),
        "calibration": _table(
            ["Model", "Temperature", "Confident >=", "Top-2 >=", "Part A confident correct", "Part A wrong flagged",
             "External confident correct", "External wrong flagged"],
            [[model, f"{result['calibration']['temperature']:.2f}", f"{result['calibration']['confidence_threshold']:.2f}",
              f"{result['calibration']['top2_threshold']:.2f}",
              *(_percent(result[group][key]) for group in ("golden_part_a", "external")
                for key in ("confident_accuracy", "wrong_flagged_rate"))] for model, result in four.items()]),
        "leakage": _table(
            ["Model", "External top-1", "Stanford test top-1, same breeds", "Difference", "Stanford test top-1, 120 breeds"],
            [[model, _percent(check["external"]["top1_accuracy"]),
              _percent(check["stanford_test_same_breeds"]["top1_accuracy"]),
              f"{100 * (check['external']['top1_accuracy'] - check['stanford_test_same_breeds']['top1_accuracy']):+.1f} points",
              _percent(check["stanford_test_all_breeds"]["top1_accuracy"])]
             for model, check in ((model, result["leakage_check"]) for model, result in four.items())]),
        "leakage_per_breed": _table(
            ["Model", *(f"{breed}: external / Stanford" for breed in breeds)],
            [[model, *(f"{_percent(result['leakage_check']['per_breed_top1'][breed]['external'])} / "
                       f"{_percent(result['leakage_check']['per_breed_top1'][breed]['stanford_test'])}"
                       for breed in breeds)] for model, result in four.items()]),
        "experiment_5": _table(
            ["Variant", "Average name rating (#22)", "Median seconds", "Average seconds", "Fallback", "Says dog",
             "Items with names", "Different names", "Real name in top 5"],
            [[variant, "-" if result["avg_name_rating"] is None else f"{result['avg_name_rating']:.2f}",
              f"{result['median_seconds']:.2f}", f"{result['avg_seconds']:.2f}",
              *(_percent(result[key]) for key in ("fallback_rate", "species_dog_rate", "items_with_names_rate")),
              str(result["distinct_names"]), _percent(result["real_name_in_top_5"])] for variant, result in five.items()]),
    }


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=int, choices=[4, 5])
    parser.add_argument("--model", help=f"4: {', '.join(backbones.ALL_BACKBONES)}; 5: {', '.join(DESCRIPTION_VARIANTS)}")
    parser.add_argument("--summary", action="store_true", help="print the tables of the result files and stop")
    parser.add_argument("--golden", type=Path, default=config.GOLDEN_PATH)
    parser.add_argument("--output", type=Path, help="default: eval/results/exp_<experiment>_<model>.json")
    args = parser.parse_args(argv)
    if args.summary:
        print("\n\n".join(f"## {name}\n\n{table}" for name, table in summary_tables().items()))
        return
    if args.experiment is None or args.model is None:
        parser.error("--experiment and --model are required (or --summary)")

    allowed = backbones.ALL_BACKBONES if args.experiment == 4 else DESCRIPTION_VARIANTS
    if args.model not in allowed:
        sys.exit(f"Experiment {args.experiment} has no model {args.model!r}: choose one of {', '.join(allowed)}.")
    if args.experiment == 4:
        result = run_experiment_4(args.model, args.golden)
    else:
        result = run_experiment_5(args.model, args.golden, config.EVAL_DIR / f"name_outputs_{args.model}.jsonl")

    output = args.output or RESULTS_DIR / f"exp_{args.experiment}_{args.model}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("per_item", "leakage_check")}, indent=1))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
