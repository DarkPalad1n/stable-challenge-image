"""Checks for the training script as a whole: outputs, reproducibility, queue settings, offline retrain."""

import json
import shutil
import subprocess
import sys

import pytest
from conftest import ROOT

import main

# The offline retrain receives only the Python sources, so main.py must run with exactly these.
TRAINING_SOURCES = ["main.py", "training.py", "swav.py", "swav_data.py", "training_data.py", "export_onnx.py",
                    "evaluate.py"]
FAST_SETTINGS = ["--device", "cpu", "--batch-size", "8", "--prototypes", "10"]


def train(data_path, output_dir, *extra_arguments):
    """Run main.py in-process with fast settings and return the per-epoch history."""
    main.main(["--data", str(data_path), "--output", str(output_dir), *FAST_SETTINGS, *extra_arguments])
    return json.loads((output_dir / "history.json").read_text())


def test_defaults_are_the_configuration_we_hand_in():
    # The offline retrain runs main.py without options, so these values are the submitted recipe.
    settings = vars(main.parse_arguments(["--output", "run"]))
    expected = {
        "seed": 0, "num_workers": 0,
        "epochs": 800, "batch_size": 128, "learning_rate": 5e-4, "weight_decay": 0.05,
        "lr_schedule": "constant", "warmup_epochs": 0,
        "color_jitter": [0.4, 0.4, 0.2, 0.1], "blur_probability": 0.0, "local_crop_area": [0.05, 0.14], "local_crops": 4,
        "degrade_probability": 0.3, "degraded_crops": 3,
        "backbone": "resnet9", "prototypes": 300, "epsilon": 0.05, "sinkhorn_iterations": 3, "temperature": 0.1,
        "freeze_prototypes_epochs": 1, "queue_length": 0, "mask_ratio": 0.3, "flip_average": False,
        "zoom_average": True,
        "patch_prototypes": 0, "patch_weight": 1.0,
    }
    assert {name: settings[name] for name in expected} == expected


def test_run_writes_every_output(eval_data, tmp_path):
    run_dir = tmp_path / "run"
    history = train(eval_data, run_dir, "--epochs", "2", "--eval-every", "1")
    assert {path.name for path in run_dir.iterdir()} == {"config.json", "history.json", "model.onnx", "checkpoint.pt"}
    assert [record["epoch"] for record in history] == [1, 2]
    assert all(0 <= record["score"] <= 1 for record in history)
    config = json.loads((run_dir / "config.json").read_text())
    assert config["settings"]["seed"] == 0 and config["device"] == "cpu"


def test_last_epoch_is_always_evaluated(eval_data, tmp_path):
    history = train(eval_data, tmp_path / "run", "--epochs", "2")
    assert "score" not in history[0] and "score" in history[1]


def test_evaluated_models_are_kept_on_request(eval_data, tmp_path):
    run_dir = tmp_path / "run"
    train(eval_data, run_dir, "--epochs", "3", "--eval-every", "2", "--keep-evaluated-models")
    kept = sorted(path.name for path in run_dir.glob("model-epoch*.onnx"))
    assert kept == ["model-epoch0002.onnx", "model-epoch0003.onnx"]
    assert (run_dir / "model-epoch0003.onnx").read_bytes() == (run_dir / "model.onnx").read_bytes()
    assert (run_dir / "model-epoch0002.onnx").read_bytes() != (run_dir / "model.onnx").read_bytes()
    assert json.loads((run_dir / "config.json").read_text())["settings"]["keep_evaluated_models"] is True


def test_kept_model_of_an_epoch_is_the_model_of_a_run_that_ends_there(eval_data, tmp_path):
    # This is why one long run gives the whole training curve.
    train(eval_data, tmp_path / "long", "--epochs", "2", "--eval-every", "1", "--keep-evaluated-models")
    train(eval_data, tmp_path / "short", "--epochs", "1")
    assert (tmp_path / "long" / "model-epoch0001.onnx").read_bytes() == (tmp_path / "short" / "model.onnx").read_bytes()


def test_existing_run_is_never_overwritten(eval_data, tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        train(eval_data, tmp_path / "run", "--epochs", "1")


def test_same_seed_reproduces_the_run(eval_data, tmp_path):
    first = train(eval_data, tmp_path / "first", "--epochs", "2")
    second = train(eval_data, tmp_path / "second", "--epochs", "2")
    assert [record["loss"] for record in first] == [record["loss"] for record in second]
    assert first[-1]["score"] == second[-1]["score"]


def test_evaluating_does_not_change_training(eval_data, tmp_path):
    evaluated_each_epoch = train(eval_data, tmp_path / "each", "--epochs", "2", "--eval-every", "1")
    evaluated_at_end = train(eval_data, tmp_path / "end", "--epochs", "2")
    assert [record["loss"] for record in evaluated_each_epoch] == [record["loss"] for record in evaluated_at_end]


def test_queue_changes_training_from_its_start_epoch_only(eval_data, tmp_path):
    # 41 images at batch size 8 give 5 steps per epoch; a queue of 16 is full after 2 of them.
    without_queue = train(eval_data, tmp_path / "without", "--epochs", "2")
    with_queue = train(eval_data, tmp_path / "with", "--epochs", "2", "--queue-length", "16", "--queue-start-epoch", "2")
    assert with_queue[0]["loss"] == without_queue[0]["loss"]
    assert with_queue[1]["loss"] != without_queue[1]["loss"]


def test_queue_length_is_checked_before_training(eval_data, tmp_path):
    with pytest.raises(ValueError, match="multiple of the batch size"):
        train(eval_data, tmp_path / "run", "--epochs", "1", "--queue-length", "12")


def test_schedule_settings_change_training_as_documented(eval_data, tmp_path):
    # 5 steps per epoch. The cosine decay starts after the first step, a warm-up changes the first step.
    constant = train(eval_data, tmp_path / "constant", "--epochs", "2")
    cosine = train(eval_data, tmp_path / "cosine", "--epochs", "2", "--lr-schedule", "cosine")
    warmed_up = train(eval_data, tmp_path / "warmup", "--epochs", "2", "--warmup-epochs", "1")
    assert cosine[0]["loss"] != constant[0]["loss"]
    assert warmed_up[0]["loss"] != constant[0]["loss"]
    config = json.loads((tmp_path / "cosine" / "config.json").read_text())
    assert config["settings"]["lr_schedule"] == "cosine" and config["settings"]["warmup_epochs"] == 0


def test_warmup_must_be_shorter_than_the_run(eval_data, tmp_path):
    with pytest.raises(ValueError, match="--warmup-epochs"):
        train(eval_data, tmp_path / "run", "--epochs", "2", "--warmup-epochs", "2")


def test_retrain_works_with_only_the_python_sources(eval_data, tmp_path):
    """Simulates the offline retrain: no git, no pyproject.toml, no data/ folder, a foreign working directory."""
    bare_dir = tmp_path / "bare"
    bare_dir.mkdir()
    for source in TRAINING_SOURCES:
        shutil.copy(ROOT / source, bare_dir / source)
    command = [sys.executable, str(bare_dir / "main.py"), "--data", str(eval_data), "--output", "run",
               "--epochs", "1", *FAST_SETTINGS]
    result = subprocess.run(command, cwd=bare_dir, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert (bare_dir / "run" / "model.onnx").is_file()


def test_augmentation_settings_reach_the_loader(eval_data, tmp_path):
    default = train(eval_data, tmp_path / "default", "--epochs", "1")
    blurred = train(eval_data, tmp_path / "blurred", "--epochs", "1", "--blur-probability", "1")
    jittered = train(eval_data, tmp_path / "jittered", "--epochs", "1", "--color-jitter", "0.8", "0.8", "0.8", "0.2")
    larger_local_crops = train(eval_data, tmp_path / "larger", "--epochs", "1", "--local-crop-area", "0.14", "0.4")
    assert blurred[0]["loss"] != default[0]["loss"]
    assert jittered[0]["loss"] != default[0]["loss"]
    assert larger_local_crops[0]["loss"] != default[0]["loss"]
    degraded = train(eval_data, tmp_path / "degraded", "--epochs", "1", "--degrade-probability", "1")
    assert degraded[0]["loss"] != default[0]["loss"]


@pytest.mark.parametrize("probability", ["-0.1", "1.5"])
def test_degrade_probability_is_checked_before_anything_is_written(eval_data, tmp_path, probability):
    with pytest.raises(ValueError, match="--degrade-probability"):
        train(eval_data, tmp_path / "run", "--degrade-probability", probability)
    assert not (tmp_path / "run").exists()


def test_narrow_resnet18_trains_and_exports_a_valid_submission(eval_data, tmp_path):
    history = train(eval_data, tmp_path / "run", "--epochs", "1", "--backbone", "resnet18-narrow")
    assert history[-1]["epoch"] == 1 and "score" in history[-1]
    assert (tmp_path / "run" / "model.onnx").is_file()
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert config["settings"]["backbone"] == "resnet18-narrow"


def test_masked_views_change_training_and_repeat_with_the_same_seed(eval_data, tmp_path):
    default = train(eval_data, tmp_path / "default", "--epochs", "1")
    masked = train(eval_data, tmp_path / "masked", "--epochs", "1", "--mask-ratio", "0.5")
    masked_again = train(eval_data, tmp_path / "again", "--epochs", "1", "--mask-ratio", "0.5")
    assert masked[0]["loss"] != default[0]["loss"]
    assert masked[0]["loss"] == masked_again[0]["loss"]
    assert masked[0]["score"] == masked_again[0]["score"]


def test_flip_average_changes_the_export_but_not_the_training(eval_data, tmp_path):
    plain = train(eval_data, tmp_path / "plain", "--epochs", "1", "--no-zoom-average")
    flipped = train(eval_data, tmp_path / "flipped", "--epochs", "1", "--no-zoom-average", "--flip-average")
    assert flipped[0]["loss"] == plain[0]["loss"]
    assert (tmp_path / "flipped" / "checkpoint.pt").read_bytes() == (tmp_path / "plain" / "checkpoint.pt").read_bytes()
    assert (tmp_path / "flipped" / "model.onnx").read_bytes() != (tmp_path / "plain" / "model.onnx").read_bytes()
    config = json.loads((tmp_path / "flipped" / "config.json").read_text())
    assert config["settings"]["flip_average"] is True


def test_zoom_average_changes_the_export_but_not_the_training(eval_data, tmp_path):
    flipped = train(eval_data, tmp_path / "flipped", "--epochs", "1", "--no-zoom-average", "--flip-average")
    zoomed = train(eval_data, tmp_path / "zoomed", "--epochs", "1")
    assert zoomed[0]["loss"] == flipped[0]["loss"]
    assert (tmp_path / "zoomed" / "checkpoint.pt").read_bytes() == (tmp_path / "flipped" / "checkpoint.pt").read_bytes()
    assert (tmp_path / "zoomed" / "model.onnx").read_bytes() != (tmp_path / "flipped" / "model.onnx").read_bytes()
    config = json.loads((tmp_path / "zoomed" / "config.json").read_text())
    assert config["settings"]["zoom_average"] is True and config["settings"]["flip_average"] is False


def test_zoom_and_flip_average_are_checked_before_anything_is_written(eval_data, tmp_path):
    with pytest.raises(ValueError, match="--zoom-average"):
        train(eval_data, tmp_path / "run", "--zoom-average", "--flip-average")
    assert not (tmp_path / "run").exists()


def test_patch_loss_changes_training_repeats_and_keeps_the_export_format(eval_data, tmp_path):
    masked = train(eval_data, tmp_path / "masked", "--epochs", "1", "--mask-ratio", "0.5")
    patches = train(eval_data, tmp_path / "patches", "--epochs", "1", "--mask-ratio", "0.5", "--patch-prototypes", "8")
    again = train(eval_data, tmp_path / "again", "--epochs", "1", "--mask-ratio", "0.5", "--patch-prototypes", "8")
    assert patches[0]["loss"] != masked[0]["loss"]
    assert patches[0]["loss"] == again[0]["loss"] and patches[0]["score"] == again[0]["score"]
    # Only the backbone is exported, so the patch head adds nothing to the submission file.
    sizes = [(tmp_path / name / "model.onnx").stat().st_size for name in ("masked", "patches")]
    assert abs(sizes[0] - sizes[1]) < 1024


@pytest.mark.parametrize("extra", [["--mask-ratio", "0"], ["--mask-ratio", "0.5", "--backbone", "resnet18-narrow"]])
def test_patch_prototypes_are_checked_before_anything_is_written(eval_data, tmp_path, extra):
    with pytest.raises(ValueError, match="--patch-prototypes"):
        train(eval_data, tmp_path / "run", "--patch-prototypes", "8", *extra)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("ratio", ["-0.1", "1"])
def test_mask_ratio_is_checked_before_anything_is_written(eval_data, tmp_path, ratio):
    with pytest.raises(ValueError, match="--mask-ratio"):
        train(eval_data, tmp_path / "run", "--mask-ratio", ratio)
    assert not (tmp_path / "run").exists()


def test_more_local_crops_change_training_and_repeat_with_the_same_seed(eval_data, tmp_path):
    default = train(eval_data, tmp_path / "default", "--epochs", "1", "--mask-ratio", "0.5")
    more = train(eval_data, tmp_path / "more", "--epochs", "1", "--mask-ratio", "0.5", "--local-crops", "6")
    again = train(eval_data, tmp_path / "again", "--epochs", "1", "--mask-ratio", "0.5", "--local-crops", "6")
    assert more[0]["loss"] != default[0]["loss"]
    assert more[0]["loss"] == again[0]["loss"] and more[0]["score"] == again[0]["score"]
    config = json.loads((tmp_path / "more" / "config.json").read_text())
    assert config["settings"]["local_crops"] == 6


def test_degraded_crops_change_training_and_repeat_with_the_same_seed(eval_data, tmp_path):
    default = train(eval_data, tmp_path / "default", "--epochs", "1", "--mask-ratio", "0.5", "--degraded-crops", "0")
    degraded = train(eval_data, tmp_path / "degraded", "--epochs", "1", "--mask-ratio", "0.5", "--degraded-crops", "3")
    again = train(eval_data, tmp_path / "again", "--epochs", "1", "--mask-ratio", "0.5", "--degraded-crops", "3")
    assert degraded[0]["loss"] != default[0]["loss"]
    assert degraded[0]["loss"] == again[0]["loss"] and degraded[0]["score"] == again[0]["score"]
    config = json.loads((tmp_path / "degraded" / "config.json").read_text())
    assert config["settings"]["degraded_crops"] == 3


def test_degraded_crops_are_checked_before_anything_is_written(eval_data, tmp_path):
    with pytest.raises(ValueError, match="--degraded-crops"):
        train(eval_data, tmp_path / "run", "--degraded-crops", "-1")
    assert not (tmp_path / "run").exists()


def test_local_crops_are_checked_before_anything_is_written(eval_data, tmp_path):
    with pytest.raises(ValueError, match="--local-crops"):
        train(eval_data, tmp_path / "run", "--local-crops", "-1")
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("area", [("0", "0.14"), ("0.4", "0.14"), ("0.14", "1.5")])
def test_local_crop_area_is_checked_before_anything_is_written(eval_data, tmp_path, area):
    with pytest.raises(ValueError, match="--local-crop-area"):
        train(eval_data, tmp_path / "run", "--local-crop-area", *area)
    assert not (tmp_path / "run").exists()
