"""The building blocks of a SwAV training run: device and seeds, one epoch, evaluation.

``main.py`` decides what a run does and in which order; this module implements the steps.
"""

import copy
import math
import os
import random

import numpy as np
import onnxruntime as ort
import torch
from datasets import Dataset

import evaluate
import swav
import swav_data
from export_onnx import export_onnx


def resolve_device(requested):
    """Return the requested device, or for "auto" the fastest one available."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed):
    """Seed every random number generator that training draws from.

    On CPU a run is then exactly repeatable. GPU kernels (CUDA, MPS) may still differ
    in the last digits between runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def learning_rate_factor(step, schedule, warmup_steps, total_steps):
    """The factor that scales the base learning rate at one optimiser step.

    During the warm-up the factor rises linearly and reaches 1 at the last warm-up step.
    After it, "constant" keeps 1 and "cosine" falls along half a cosine wave towards 0,
    which the step after the last one would reach. The SwAV paper combines a warm-up with
    the cosine decay; it ends at a small positive rate instead of 0.

    Args:
        step: Index of the optimiser step, counted from 0 over the whole run.
        schedule: "constant" or "cosine".
        warmup_steps: Number of warm-up steps at the start of the run; 0 = no warm-up.
        total_steps: Number of optimiser steps of the whole run.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if schedule == "constant":
        return 1.0
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


def make_scheduler(optimizer, schedule, warmup_steps, total_steps):
    """A scheduler that sets the learning rate of every step with ``learning_rate_factor``.

    Call its ``step()`` once after each optimiser step, as ``train_one_epoch`` does.
    """
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, schedule, warmup_steps, total_steps))


def train_one_epoch(model, loader, optimizer, loss_function, device, freeze_prototypes, queue=None, scheduler=None,
                    mask_ratio=0.0, mask_generator=None, patch_loss_function=None, patch_weight=1.0,
                    num_degraded=0):
    """Run one pass over the training data and return the mean loss.

    Args:
        model: The ``swav.SwAVModel`` being trained.
        loader: Multi-crop loader from ``swav_data.make_train_loader``.
        optimizer: Optimizer over all model parameters.
        loss_function: Maps the model's crop scores (and ``queue_scores``) to the scalar
            SwAV loss.
        device: Device the model lives on.
        freeze_prototypes: If true, the prototype gradients are discarded, so the
            optimizer leaves the prototypes unchanged (AdamW skips parameters without a
            gradient, weight decay included). The SwAV paper does this in the first epoch.
        queue: Optional ``swav.FeatureQueue``. Every batch is pushed into it; once full,
            its scores enter Sinkhorn before the batch is pushed, so it holds earlier
            batches only.
        scheduler: Optional learning-rate scheduler from ``make_scheduler``, advanced
            after every optimiser step. Without one the learning rate stays as it is.
        mask_ratio: If above 0, every global crop gets a masked copy (``swav.mask_patches``
            with this share of hidden patches). The copies are appended after the local
            crops, so like them they only predict the targets of the global crops.
        mask_generator: CPU ``torch.Generator`` for the hidden patches; required if
            ``mask_ratio`` is above 0.
        patch_loss_function: Optional; maps the patch scores and the hidden positions to the
            patch loss (``swav.patch_swav_loss`` with the run's settings). Needs ``mask_ratio``
            above 0 and a model with patch prototypes. Its value, times ``patch_weight``, is
            added to the SwAV loss. The patch prototypes are frozen like the prototypes.
        patch_weight: Weight of the patch loss.
        num_degraded: Number of degraded crops at the end of each loader batch
            (``swav_data.make_train_loader``); the model embeds them in a pass of their own.
    """
    model.train()
    total_loss = 0.0
    for crops in loader:
        model.normalize_prototypes()
        crops = [crop.to(device) for crop in crops]
        num_masked = 0
        hidden = []
        if mask_ratio > 0:
            global_crops = crops[:swav_data.NUM_GLOBAL_CROPS]
            if patch_loss_function is None:
                masked = [swav.mask_patches(crop, mask_ratio, mask_generator) for crop in global_crops]
            else:
                masked, hidden = zip(*[swav.mask_patches(crop, mask_ratio, mask_generator, return_hidden=True)
                                       for crop in global_crops])
                masked = list(masked)
            crops, num_masked = crops + masked, len(masked)
        if patch_loss_function is None:
            crop_projections, crop_scores = model(crops, num_masked, num_degraded=num_degraded)
        else:
            crop_projections, crop_scores, patch_scores = model(crops, num_masked, swav_data.NUM_GLOBAL_CROPS,
                                                                num_degraded)
        queue_scores = None
        if queue is not None:
            if queue.is_full:
                queue_scores = queue.scores(model.prototypes)
            queue.push(crop_projections)
        loss = loss_function(crop_scores, queue_scores=queue_scores)
        if patch_loss_function is not None:
            loss = loss + patch_weight * patch_loss_function(patch_scores, list(hidden))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if freeze_prototypes:
            model.prototypes.weight.grad = None
            if model.patch_prototypes is not None:
                model.patch_prototypes.weight.grad = None
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def available_cpus():
    """CPUs this process may use: on a cluster node only the job's share, elsewhere all of them.

    ``os.cpu_count()`` counts every CPU of the machine. A Slurm job is limited to its own
    CPUs, and starting a thread for each of the others would only make the threads compete.
    """
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count()


def embed_labelled_images(model_path, data_path):
    """Embed every labelled image of ``data_path`` with the ONNX model, as evaluate.py does.

    ``evaluate.evaluate`` starts one onnxruntime thread per CPU of the machine. This
    function differs from it in the thread count only: it uses ``available_cpus()``.

    Returns:
        Features [num_labelled, dim] and labels [num_labelled].
    """
    images = Dataset.from_parquet(str(data_path))
    images = images.select(np.flatnonzero(np.asarray(images["label"]) != evaluate.UNLABELLED))
    options = ort.SessionOptions()
    options.intra_op_num_threads = available_cpus()
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    return evaluate.embed(session, images), np.asarray(images["label"])


def probe_score(model_path, data_path):
    """evaluate.py's score: leave-one-out accuracy of its ridge probe on the labelled images."""
    features, labels = embed_labelled_images(model_path, data_path)
    return float((evaluate.Ridge().fit(features, labels).loo_pred == labels).mean())


def export_and_evaluate(model, onnx_path, data_path, flip_average=False, zoom_average=False):
    """Export the backbone in the submission format and return its probe score.

    The export works on a copy, because ``export_onnx`` moves its model to the CPU and
    into eval mode. It also draws a random test input, so the CPU random state is saved
    and restored: an evaluation must not change the rest of the training run.

    Args:
        flip_average: Export ``swav.FlipAverage`` around the backbone: the mean of the embeddings
            of an image and of the image mirrored left-right.
        zoom_average: Export ``swav.ZoomFlipAverage`` around the backbone: the mean over enlarged
            centre crops and their mirror images. Not together with ``flip_average``.
    """
    if flip_average and zoom_average:
        raise ValueError("zoom_average already includes the mirror images; set only one of the two")
    encoder = copy.deepcopy(model.backbone)
    if flip_average:
        encoder = swav.FlipAverage(encoder)
    if zoom_average:
        encoder = swav.ZoomFlipAverage(encoder)
    with torch.random.fork_rng(devices=[]):
        export_onnx(encoder, str(onnx_path))
    return probe_score(onnx_path, data_path)
