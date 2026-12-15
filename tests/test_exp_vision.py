"""Vision experiments (issue #20). Fake models everywhere: no weights, no LM Studio, no Chroma."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
from PIL import Image, ImageDraw  # noqa: E402

import config  # noqa: E402
from eval.experiments import exp_vision as ev  # noqa: E402
from scripts import download_external_photos as dep  # noqa: E402
from shared.breeds import load_breeds_map  # noqa: E402
from shared.schemas import DescribePetOutput, IdentifyBreedOutput  # noqa: E402
from utils import backbones  # noqa: E402
from utils.colour_heuristic import colour_heuristic, nearest_pet_colour  # noqa: E402

THRESHOLDS = {"confidence_threshold": 0.8, "top2_threshold": 0.4}


# --- backbones ---------------------------------------------------------------------------------
def test_convnext_keeps_the_file_names_identify_breed_uses():
    assert backbones.checkpoint_path("convnext_tiny").name == "convnext_tiny_stanford120.pt"
    assert backbones.temperature_path("convnext_tiny").name == "temperature.json"
    assert backbones.threshold_path("convnext_tiny").name == "threshold.json"
    assert backbones.temperature_path("vit_b_16").name == "temperature_vit_b_16.json"
    assert backbones.metrics_path("efficientnet_b0").name == "metrics_efficientnet_b0.json"


@pytest.mark.parametrize("name", ["convnext_tiny", "efficientnet_b0"])
def test_build_model_has_a_120_class_head(name):
    model = backbones.build_model(name, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 120)


def test_unknown_models_are_rejected():
    with pytest.raises(ValueError):
        backbones.build_model("resnet50", pretrained=False)
    with pytest.raises(ValueError):
        backbones.load_backbone("resnet50", torch.device("cpu"))
    with pytest.raises(SystemExit):
        ev.main(["--experiment", "4", "--model", "smolvlm"])
    with pytest.raises(SystemExit):
        ev.main(["--experiment", "5", "--model", "vit_b_16"])


def test_clip_prompts_read_naturally():
    assert backbones.clip_prompt("Beagle") == "a photo of a Beagle, a type of dog."
    assert backbones.clip_prompt("Poodle (Toy)") == "a photo of a Toy Poodle, a type of dog."


# --- experiment 4 --------------------------------------------------------------------------------
@pytest.mark.parametrize("top1, decision", [(0.95, "confident"), (0.8, "confident"), (0.79, "top2"),
                                            (0.4, "top2"), (0.39, "retry")])
def test_decide_uses_the_thresholds_of_the_model(top1, decision):
    assert ev.decide(top1, THRESHOLDS) == decision


def fake_backbone(table: dict[str, list[float]]) -> SimpleNamespace:
    """A model that returns the given probabilities (as log-probabilities) for each photo name."""
    return SimpleNamespace(
        class_names=["Beagle", "Pug", "Boxer"],
        load_image=lambda path: torch.tensor(table[path.name]).log(),
        logits=lambda batch: batch,
    )


def test_classify_and_summarise(tmp_path):
    table = {"a.jpg": [0.9, 0.06, 0.04], "b.jpg": [0.5, 0.3, 0.2], "c.jpg": [0.36, 0.34, 0.3], "d.jpg": [0.85, 0.1, 0.05]}
    photos = [(name, tmp_path / name, breed) for name, breed in
              (("a.jpg", "Beagle"), ("b.jpg", "Pug"), ("c.jpg", "Beagle"), ("d.jpg", "Boxer"))]
    rows = ev.classify(fake_backbone(table), 1.0, THRESHOLDS, photos, batch_size=3)
    assert [row["decision"] for row in rows] == ["confident", "top2", "retry", "confident"]
    assert [row["top1_correct"] for row in rows] == [True, False, True, False]
    assert rows[0]["top3"] == ["Beagle", "Pug", "Boxer"] and rows[0]["confidence"] == 0.9
    assert ev.summarise(rows) == {
        "num_images": 4, "top1_accuracy": 0.5, "top3_accuracy": 1.0, "not_sure_rate": 0.5, "retry_rate": 0.25,
        "confident_accuracy": 0.5, "wrong_flagged_rate": 0.5}


def test_temperature_changes_the_confidence_but_not_the_order(tmp_path):
    photos = [("a.jpg", tmp_path / "a.jpg", "Beagle")]
    table = {"a.jpg": [0.6, 0.3, 0.1]}
    sharp, soft = (ev.classify(fake_backbone(table), t, THRESHOLDS, photos)[0] for t in (0.5, 2.0))
    assert sharp["confidence"] > 0.6 > soft["confidence"] and sharp["top3"] == soft["top3"]


def test_empty_groups_give_none_not_a_crash():
    assert ev.summarise([])["top1_accuracy"] is None


def test_leakage_check_compares_only_the_same_breeds():
    def row(breed, right):
        return {"expected_breed": breed, "top1_correct": right, "top3_correct": right, "decision": "confident"}
    check = ev.leakage_check([row("Pug", True), row("Pug", False)],
                             [row("Pug", True), row("Beagle", False), row("Beagle", False)])
    assert check["external"]["top1_accuracy"] == 0.5
    assert check["stanford_test_same_breeds"]["num_images"] == 1
    assert check["stanford_test_all_breeds"]["num_images"] == 3
    assert check["per_breed_top1"] == {"Pug": {"external": 0.5, "stanford_test": 1.0}}


# --- colour heuristic ------------------------------------------------------------------------------
@pytest.mark.parametrize("rgb, colour", [((15, 15, 15), "black"), ((250, 250, 250), "white"), ((130, 130, 130), "gray"),
                                         ((95, 65, 45), "brown"), ((230, 215, 185), "cream")])
def test_nearest_pet_colour(rgb, colour):
    assert nearest_pet_colour(rgb) == colour


@pytest.mark.parametrize("coat, expected", [((20, 18, 18), "black"), ((245, 245, 243), "white"), ((100, 70, 48), "brown")])
@pytest.mark.parametrize("background", [(60, 150, 50), (70, 120, 220)])   # grass, sky
def test_colour_heuristic_ignores_grass_and_sky(tmp_path, coat, expected, background):
    image = Image.new("RGB", (300, 200), background)
    ImageDraw.Draw(image).ellipse((115, 60, 185, 140), fill=coat)   # smaller than the background around it
    image.save(tmp_path / "dog.png")
    assert colour_heuristic(str(tmp_path / "dog.png")) == expected


def test_colour_heuristic_handles_a_one_colour_photo(tmp_path):
    Image.new("RGB", (50, 50), (60, 150, 50)).save(tmp_path / "grass.png")
    assert colour_heuristic(str(tmp_path / "grass.png")) in config.PET_COLOURS


# --- experiment 5 ----------------------------------------------------------------------------------
@pytest.mark.parametrize("weight, size", [(4.0, "small"), (10.0, "small"), (20.0, "medium"), (25.0, "medium"),
                                          (40.0, "large"), (None, "medium")])
def test_size_from_weight(weight, size):
    assert ev.size_from_weight(weight) == size


@pytest.mark.parametrize("confidence, text", [(0.97, "A small white Pug."), (0.5, "A medium white dog.")])
def test_heuristic_names_the_breed_only_when_sure(monkeypatch, tmp_path, confidence, text):
    decision = "confident" if confidence > config.CONFIDENCE_HIGH else "top2"
    found = IdentifyBreedOutput(top3=[{"breed": "Pug", "confidence": confidence}], decision=decision,
                                is_confident=decision == "confident", kind="breed")
    monkeypatch.setattr(ev.breed_id, "identify_file", lambda path: found)
    monkeypatch.setattr(ev, "colour_heuristic", lambda path: "white")
    described = ev.describe_with_heuristic(tmp_path / "x.jpg")
    assert described.description == text and described.main_colour == "white" and described.species == "dog"


def test_experiment_5_writes_one_line_per_item_and_no_names_after_a_fallback(monkeypatch, tmp_path):
    from mcp_server.tools import names

    golden = tmp_path / "golden.jsonl"
    golden.write_text("".join(json.dumps({
        "id": f"E_00{n}", "part": "E", "input": {"image_id": f"E_00{n}.jpg", "description": "x"},
        "expected": {"real_name": real}, "source_ids": ["pf:abc"]}) + "\n"
        for n, real in ((1, "Luna"), (2, "Rex"))), encoding="utf-8")
    good = DescribePetOutput(species="dog", main_colour="brown", size="small", description="A small brown dog.")
    described = {"E_001.jpg": good, "E_002.jpg": ev.breed_id.FALLBACK_DESCRIPTION}
    monkeypatch.setattr(ev, "describer", lambda variant: lambda path: described[path.name])
    monkeypatch.setattr(ev, "check_vision_model", lambda variant: None)
    asked = []

    def suggest(**kwargs):
        asked.append(kwargs)
        return SimpleNamespace(names=[SimpleNamespace(name=n) for n in ("Max", "luna", "Coco", "Bo", "Sam", "Extra")])
    monkeypatch.setattr(names, "suggest_names", suggest)

    result = ev.run_experiment_5("smolvlm", golden, tmp_path / "names.jsonl")
    rows = [json.loads(line) for line in (tmp_path / "names.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["item_id"] for row in rows] == ["E_001", "E_002"]
    assert rows[0]["names_suggested"] == ["Max", "luna", "Coco", "Bo", "Sam"] and rows[1]["names_suggested"] == []
    assert {row["system_version"] for row in rows} == {"v_smolvlm"}
    assert asked == [{"species": "dog", "colour": "brown", "description": "A small brown dog."}]
    assert result["avg_name_rating"] is None and result["fallback_rate"] == 0.5
    assert result["real_name_in_top_5"] == 0.5 and result["real_name_top_1"] == 0.0


def test_a_missing_vision_model_stops_the_run(monkeypatch):
    client = SimpleNamespace(models=SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="other")])))
    monkeypatch.setattr(ev.breed_id, "_vision_client", lambda: client)
    with pytest.raises(SystemExit, match="LM Studio does not list"):
        ev.check_vision_model("qwen25_vl_3b")


def test_vlm_variants_call_describe_photo_with_their_own_model(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(ev.breed_id, "describe_photo", lambda path, model_id: asked.append(model_id))
    for variant in ev.VISION_MODELS:
        ev.describer(variant)(tmp_path / "x.jpg")
    assert asked == list(ev.VISION_MODELS.values()) and len(set(asked)) == 2


# --- external photos ----------------------------------------------------------------------------------
def commons_page(title, year="2018-05-01", licence="CC BY-SA 4.0", mime="image/jpeg"):
    return {"title": f"File:{title}", "imageinfo": [{
        "mime": mime, "thumburl": "https://example.org/t.jpg", "descriptionurl": "https://example.org/p",
        "extmetadata": {"DateTimeOriginal": {"value": year}, "LicenseShortName": {"value": licence},
                        "Artist": {"value": "<a href='x'>Ann &amp; Bo</a>"}}}]}


def test_only_free_recent_single_dog_photos_are_candidates(monkeypatch):
    pages = [commons_page("Good.jpg"), commons_page("Old.jpg", year="2009-01-01"), commons_page("NoDate.jpg", year=""),
             commons_page("NC.jpg", licence="CC BY-NC 2.0"), commons_page("Drawing of a beagle.jpg"),
             commons_page("Beagle mix.jpg"), commons_page("Map.png", mime="image/png")]
    monkeypatch.setattr(dep, "_api", lambda **_: {"query": {"pages": pages}})
    found = dep.candidates("Beagle")
    assert [item["title"] for item in found] == ["File:Good.jpg"]
    assert found[0]["author"] == "Ann & Bo" and found[0]["year"] == 2018


def test_saved_photos_are_small_and_have_no_metadata(tmp_path):
    exif = Image.Exif()
    exif[0x0112], exif[0x010F] = 6, "Camera maker"
    buffer = io.BytesIO()
    Image.new("RGB", (2000, 1000), "red").save(buffer, "JPEG", exif=exif)
    digest = dep.save_photo(buffer.getvalue(), tmp_path / "x.jpg")
    with Image.open(tmp_path / "x.jpg") as saved:
        assert saved.size == (320, 640) and not saved.getexif()
    assert digest == hashlib.sha256((tmp_path / "x.jpg").read_bytes()).hexdigest()


def test_committed_external_photos_match_their_manifest():
    manifest = json.loads((ev.EXTERNAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    photos = manifest["photos"]
    per_breed = Counter(photo["breed"] for photo in photos)
    assert len(per_breed) >= 5 and min(per_breed.values()) >= 20
    assert len({photo["sha256"] for photo in photos}) == len(photos)
    for photo in photos:
        path = ev.EXTERNAL_DIR / photo["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == photo["sha256"], photo["file"]
        assert load_breeds_map()[photo["breed"]]["stanford_label"]
        assert dep.LICENCE_RE.match(photo["license"]) and photo["author"] and photo["source"].startswith("https://")
        assert photo["year"] >= manifest["min_year"] >= 2012     # taken after ImageNet was collected
    on_disk = {path.relative_to(ev.EXTERNAL_DIR).as_posix() for path in ev.EXTERNAL_DIR.rglob("*.jpg")}
    assert on_disk == {photo["file"] for photo in photos}


# --- committed results -----------------------------------------------------------------------------------
@pytest.mark.parametrize("model", backbones.ALL_BACKBONES)
def test_committed_experiment_4_results(model):
    result = json.loads((ev.RESULTS_DIR / f"exp_4_{model}.json").read_text(encoding="utf-8"))
    assert (result["experiment"], result["variant"]) == (4, model)
    for group in ("combined", "golden_part_a", "external"):
        assert result[group]["num_images"] > 0 and 0 <= result[group]["top1_accuracy"] <= result[group]["top3_accuracy"] <= 1
    assert result["golden_part_a"]["num_images"] == 100 and result["external"]["num_images"] >= 100
    assert len(result["leakage_check"]["per_breed_top1"]) >= 5
    threshold = json.loads(backbones.threshold_path(model).read_text(encoding="utf-8"))
    assert threshold["tuned_on"] == "validation split" and threshold["method"] == "trial and error"
    assert result["calibration"]["confidence_threshold"] == threshold["confidence_threshold"]


@pytest.mark.parametrize("variant", ev.DESCRIPTION_VARIANTS)
def test_committed_experiment_5_results(variant):
    result = json.loads((ev.RESULTS_DIR / f"exp_5_{variant}.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in
            (config.EVAL_DIR / f"name_outputs_{variant}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert (result["experiment"], result["variant"], result["num_items"]) == (5, variant, 50)
    assert len(rows) == 50 == len({row["item_id"] for row in rows})
    for row in rows:
        assert row["system_version"] == ev.SYSTEM_VERSIONS[variant] and len(row["names_suggested"]) <= 5
        DescribePetOutput.model_validate(row["description"])


def test_the_summary_shows_the_committed_numbers():
    summary = (ev.RESULTS_DIR / "vision_experiment_summary.md").read_text(encoding="utf-8")
    for name, table in ev.summary_tables().items():
        assert table in summary, name
