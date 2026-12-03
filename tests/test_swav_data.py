"""Checks for the SwAV multi-crop loader: crop shapes, no labels, seeded reproducibility, augmentations."""

import numpy as np
import pytest
import torch
from conftest import images
from datasets import Dataset, Features, Image, Value
from PIL import Image as PILImage
from stable_pretraining.data import transforms

import swav_data

NUM_IMAGES = 10
BATCH_SIZE = 4


@pytest.fixture
def labelled_parquet(tmp_path):
    """A small train.parquet look-alike in which every image carries a label."""
    path = tmp_path / "train.parquet"
    labels = list(range(NUM_IMAGES))
    Dataset.from_dict(
        {"image": images(labels, np.random.default_rng(0)), "label": labels},
        features=Features({"image": Image(), "label": Value("int64")}),
    ).to_parquet(path)
    return str(path)


def first_batch(parquet_path, seed):
    """Seed torch the way the training script does, then return the first batch."""
    torch.manual_seed(seed)
    loader = swav_data.make_train_loader(parquet_path, batch_size=BATCH_SIZE, seed=seed)
    return next(iter(loader))


def test_batch_holds_global_crops_then_local_crops(labelled_parquet):
    crops = first_batch(labelled_parquet, seed=0)
    global_shape = (BATCH_SIZE, 3, swav_data.GLOBAL_CROP_SIZE, swav_data.GLOBAL_CROP_SIZE)
    local_shape = (BATCH_SIZE, 3, swav_data.LOCAL_CROP_SIZE, swav_data.LOCAL_CROP_SIZE)
    expected_shapes = [global_shape] * swav_data.NUM_GLOBAL_CROPS + [local_shape] * swav_data.NUM_LOCAL_CROPS
    assert [tuple(crop_batch.shape) for crop_batch in crops] == expected_shapes
    assert all(crop_batch.dtype == torch.float32 for crop_batch in crops)


def test_labels_never_reach_the_loader(labelled_parquet):
    dataset = swav_data.UnlabelledImages(labelled_parquet, swav_data.multicrop_augmentations())
    assert dataset.images.column_names == ["image"]
    assert all(isinstance(crop, torch.Tensor) for crop in dataset[0])


def test_same_seed_gives_identical_batches(labelled_parquet):
    batch_a, batch_b = first_batch(labelled_parquet, seed=0), first_batch(labelled_parquet, seed=0)
    assert all(torch.equal(crop_a, crop_b) for crop_a, crop_b in zip(batch_a, batch_b))


def test_different_seeds_give_different_batches(labelled_parquet):
    batch_a, batch_b = first_batch(labelled_parquet, seed=0), first_batch(labelled_parquet, seed=1)
    assert not torch.equal(batch_a[0], batch_b[0])


def test_incomplete_last_batch_is_dropped(labelled_parquet):
    torch.manual_seed(0)
    loader = swav_data.make_train_loader(labelled_parquet, batch_size=BATCH_SIZE, seed=0)
    assert len(loader) == NUM_IMAGES // BATCH_SIZE
    assert all(len(crops[0]) == BATCH_SIZE for crops in loader)


def augmentation_steps(**settings):
    """The types of the steps in a global-crop pipeline built with ``settings``."""
    pipeline = swav_data.crop_augmentation(swav_data.GLOBAL_CROP_SIZE, swav_data.GLOBAL_CROP_AREA, **settings)
    return pipeline.args


def test_blur_is_left_out_unless_enabled():
    def blur_steps(**settings):
        return [step for step in augmentation_steps(**settings) if isinstance(step, transforms.PILGaussianBlur)]

    assert blur_steps() == []
    assert blur_steps(blur_probability=0.0) == []
    [blur] = blur_steps(blur_probability=0.5)
    assert blur.p == 0.5 and tuple(blur.sigma) == swav_data.BLUR_RADIUS


def test_color_jitter_strength_is_configurable():
    [jitter] = [step for step in augmentation_steps(color_jitter=(0.8, 0.8, 0.8, 0.2))
                if isinstance(step, transforms.ColorJitter)]
    ranges = [jitter.brightness, jitter.contrast, jitter.saturation, jitter.hue]
    assert ranges == [pytest.approx((0.2, 1.8))] * 3 + [pytest.approx((-0.2, 0.2))]


def crop_areas(pipelines):
    """The (min, max) area of the random crop step in each pipeline."""
    return [tuple(step.scale) for pipeline in pipelines for step in pipeline.args
            if isinstance(step, transforms.RandomResizedCrop)]


def test_local_crop_area_is_configurable_and_leaves_the_global_crops_alone():
    default = crop_areas(swav_data.multicrop_augmentations())
    larger = crop_areas(swav_data.multicrop_augmentations(local_crop_area=(0.14, 0.4)))
    num_global = swav_data.NUM_GLOBAL_CROPS
    assert default == [swav_data.GLOBAL_CROP_AREA] * num_global + [swav_data.LOCAL_CROP_AREA] * swav_data.NUM_LOCAL_CROPS
    assert larger == [swav_data.GLOBAL_CROP_AREA] * num_global + [(0.14, 0.4)] * swav_data.NUM_LOCAL_CROPS


@pytest.mark.parametrize("num_local_crops", [0, 6])
def test_number_of_local_crops_is_configurable(labelled_parquet, num_local_crops):
    torch.manual_seed(0)
    loader = swav_data.make_train_loader(labelled_parquet, batch_size=BATCH_SIZE, seed=0, num_local_crops=num_local_crops)
    global_shape = (BATCH_SIZE, 3, swav_data.GLOBAL_CROP_SIZE, swav_data.GLOBAL_CROP_SIZE)
    local_shape = (BATCH_SIZE, 3, swav_data.LOCAL_CROP_SIZE, swav_data.LOCAL_CROP_SIZE)
    assert [tuple(crop_batch.shape) for crop_batch in next(iter(loader))] == \
        [global_shape] * swav_data.NUM_GLOBAL_CROPS + [local_shape] * num_local_crops
    areas = crop_areas(swav_data.multicrop_augmentations(num_local_crops=num_local_crops))
    assert areas == [swav_data.GLOBAL_CROP_AREA] * swav_data.NUM_GLOBAL_CROPS + [swav_data.LOCAL_CROP_AREA] * num_local_crops


def degrade_probabilities(pipelines):
    """The probability of the Degrade step in each pipeline, or None if it has none."""
    return [next((step.p for step in pipeline.args if isinstance(step, swav_data.Degrade)), None)
            for pipeline in pipelines]


def test_degraded_crops_come_last_at_the_global_size(labelled_parquet):
    torch.manual_seed(0)
    loader = swav_data.make_train_loader(labelled_parquet, batch_size=BATCH_SIZE, seed=0, num_degraded_crops=3)
    global_shape = (BATCH_SIZE, 3, swav_data.GLOBAL_CROP_SIZE, swav_data.GLOBAL_CROP_SIZE)
    local_shape = (BATCH_SIZE, 3, swav_data.LOCAL_CROP_SIZE, swav_data.LOCAL_CROP_SIZE)
    assert [tuple(crop_batch.shape) for crop_batch in next(iter(loader))] == \
        [global_shape] * swav_data.NUM_GLOBAL_CROPS + [local_shape] * swav_data.NUM_LOCAL_CROPS + [global_shape] * 3
    areas = crop_areas(swav_data.multicrop_augmentations(num_degraded_crops=3))
    assert areas[-3:] == [swav_data.GLOBAL_CROP_AREA] * 3


@pytest.mark.parametrize("degrade_probability", [0.0, 0.3])
def test_degraded_crops_are_always_degraded_and_leave_the_other_crops_alone(degrade_probability):
    num_other = swav_data.NUM_GLOBAL_CROPS + swav_data.NUM_LOCAL_CROPS
    other = None if degrade_probability == 0 else degrade_probability
    probabilities = degrade_probabilities(swav_data.multicrop_augmentations(
        degrade_probability=degrade_probability, num_degraded_crops=2))
    assert probabilities == [other] * num_other + [1.0] * 2
    assert degrade_probabilities(swav_data.multicrop_augmentations(degrade_probability=degrade_probability)) == \
        [other] * num_other


def test_larger_local_crops_keep_their_size(labelled_parquet):
    torch.manual_seed(0)
    loader = swav_data.make_train_loader(labelled_parquet, batch_size=BATCH_SIZE, seed=0, local_crop_area=(0.14, 0.4))
    crops = next(iter(loader))
    local_shape = (BATCH_SIZE, 3, swav_data.LOCAL_CROP_SIZE, swav_data.LOCAL_CROP_SIZE)
    assert [tuple(crop_batch.shape) for crop_batch in crops[swav_data.NUM_GLOBAL_CROPS:]] == \
        [local_shape] * swav_data.NUM_LOCAL_CROPS


def neighbour_difference(crop):
    """Mean absolute difference between horizontally adjacent pixels: high for sharp crops."""
    return (crop[..., 1:] - crop[..., :-1]).abs().mean().item()


def test_blur_smooths_the_crop_and_changes_nothing_else():
    # Blur is the last random step, so with the same seed both pipelines produce the same
    # crop up to the blur: any difference comes from the blur alone.
    noise = PILImage.fromarray(np.random.default_rng(0).integers(0, 256, (96, 96, 3), dtype=np.uint8))
    for seed in range(5):
        crops = []
        for blur_probability in (0.0, 1.0):
            torch.manual_seed(seed)
            augment = swav_data.crop_augmentation(swav_data.GLOBAL_CROP_SIZE, swav_data.GLOBAL_CROP_AREA,
                                                  blur_probability=blur_probability)
            crops.append(augment({"image": noise})["image"])
        sharp, blurred = crops
        assert neighbour_difference(blurred) < neighbour_difference(sharp)
        torch.testing.assert_close(blurred.mean(), sharp.mean(), atol=0.05, rtol=0)


def textured_crop(size=swav_data.GLOBAL_CROP_SIZE, seed=0):
    """An RGB crop with fine detail, so that every degradation visibly changes it."""
    return PILImage.fromarray(np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8))


def test_degrade_is_left_out_unless_enabled():
    def degrade_steps(**settings):
        return [step for step in augmentation_steps(**settings) if isinstance(step, swav_data.Degrade)]

    assert degrade_steps() == []
    assert degrade_steps(degrade_probability=0.0) == []
    [degrade] = degrade_steps(degrade_probability=0.3)
    assert degrade.p == 0.3


@pytest.mark.parametrize("degradation, strength", [(swav_data.add_noise, 0.05), (swav_data.blur, 1.0),
                                                   (swav_data.lower_resolution, 0.5)])
@pytest.mark.parametrize("size", [swav_data.GLOBAL_CROP_SIZE, swav_data.LOCAL_CROP_SIZE])
def test_every_degradation_changes_the_crop_and_keeps_its_format(degradation, strength, size):
    crop = textured_crop(size)
    degraded = degradation(crop, strength)
    assert degraded.size == crop.size and degraded.mode == "RGB"
    assert neighbour_difference(torch.tensor(np.asarray(degraded), dtype=torch.float32)) != \
        neighbour_difference(torch.tensor(np.asarray(crop), dtype=torch.float32))


def test_degrade_always_or_never_applies_at_probability_one_or_zero():
    crop = textured_crop()
    torch.manual_seed(0)
    assert swav_data.Degrade(0.0)({"image": crop})["image"] is crop
    for seed in range(5):
        torch.manual_seed(seed)
        degraded = swav_data.Degrade(1.0)({"image": crop})["image"]
        assert not np.array_equal(np.asarray(degraded), np.asarray(crop))


def test_degrade_is_repeatable_with_the_same_torch_seed():
    crops = []
    for _ in range(2):
        torch.manual_seed(3)
        crops.append([np.asarray(swav_data.Degrade(0.5)({"image": textured_crop(seed=s)})["image"]) for s in range(8)])
    assert all(np.array_equal(a, b) for a, b in zip(*crops))
