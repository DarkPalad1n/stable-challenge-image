"""Train an image encoder (ResNet9 by default) with SwAV on train.parquet and export it for the challenge.

    uv run main.py --data data/train.parquet --output runs/swav-s0 [--seed 0] ...

Without further options this trains the configuration we hand in: a ResNet9, batch 128 for 800
epochs; 30% of the crops degraded, three extra crops that are always degraded, and masked copies
of the global crops (30% of the patches hidden); the export averages over enlarged centre crops
and their mirror images. SWAV-SUMMARY.md (sections 4.5-4.12) gives the measurements behind each
choice. On an L40S one such run took 10 to 11.3 hours; a Titan RTX (24 GB) is about twice as slow.
Batch 128 needs more than 11 GB of GPU memory; it ran out of memory on an RTX 2080 Ti. Those runs
loaded the data with --num-workers 4. The default is 0, which runs everywhere but is slower and
draws other augmentations, so a run with the defaults is the same recipe but not the same run.

Writes into --output, which must not exist yet:

    config.json     every setting of the run plus the library versions
    history.json    per epoch: mean training loss and, on evaluation epochs, the probe score
    model.onnx      the trained backbone in the submission format
    model-epochNNNN.onnx   with --keep-evaluated-models: the backbone after every evaluated epoch
    checkpoint.pt   weights of the full SwAV model (backbone, projector and prototypes)

The probe score is evaluate.py's leave-one-out accuracy on the labelled training images,
computed by ``training.probe_score`` with only the CPUs this process may use.
Labels are used there only, for monitoring; the training objective never sees them.
Training needs no internet, no git and no files besides the Python sources and the data.
"""

import argparse
import functools
import json
import platform
import shutil
import time
from pathlib import Path

import stable_pretraining as spt
import torch

import swav
import swav_data
import training
from training_data import DEFAULT_PATH


def parse_arguments(argv=None):
    """Read the command line; the defaults are the configuration we hand in."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=DEFAULT_PATH, help="path to train.parquet")
    parser.add_argument("--output", type=Path, required=True, help="new directory for this run's outputs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="data loading processes; 0 = main process, which runs everywhere. Each worker "
                             "draws its own augmentations, so another number trains another run; our "
                             "cluster runs used 4")
    parser.add_argument("--eval-every", type=int, default=0,
                        help="also evaluate every N epochs; 0 = only after the last epoch")
    parser.add_argument("--keep-evaluated-models", action="store_true",
                        help="keep the model of every evaluated epoch as model-epochNNNN.onnx. With the "
                             "constant learning rate, epoch N of a long run is a run of N epochs")
    parser.add_argument("--flip-average", action="store_true",
                        help="export an encoder that averages the embeddings of each image and of the image "
                             "mirrored left-right (swav.FlipAverage); training is unchanged")
    parser.add_argument("--zoom-average", action=argparse.BooleanOptionalAction, default=True,
                        help="export an encoder that averages the embeddings of six views: centre crops of "
                             f"{', '.join(map(str, swav.ZOOM_CROP_SIZES))} px, each enlarged to {swav.IMAGE_SIZE} px, "
                             "and their mirror images (swav.ZoomFlipAverage); training is unchanged. "
                             "Includes the mirror images, so --flip-average needs --no-zoom-average; "
                             "--no-zoom-average alone exports the plain backbone")

    training = parser.add_argument_group("training")
    training.add_argument("--epochs", type=int, default=800)
    training.add_argument("--batch-size", type=int, default=128)
    training.add_argument("--learning-rate", type=float, default=5e-4)
    training.add_argument("--weight-decay", type=float, default=0.05)
    training.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant",
                          help="learning rate after the warm-up: constant, or cosine decay towards 0 at the "
                               "end of the run (as in the SwAV paper), which ties the run to its --epochs")
    training.add_argument("--warmup-epochs", type=int, default=0,
                          help="initial epochs in which the learning rate rises linearly to --learning-rate; "
                               "the SwAV paper uses 10")

    augmentation = parser.add_argument_group("augmentation")
    augmentation.add_argument("--color-jitter", type=float, nargs=4, default=list(swav_data.DEFAULT_COLOR_JITTER),
                              metavar=("BRIGHTNESS", "CONTRAST", "SATURATION", "HUE"),
                              help="colour jitter strength; the SwAV paper uses 0.8 0.8 0.8 0.2")
    augmentation.add_argument("--blur-probability", type=float, default=0.0,
                              help="chance that a crop is Gaussian-blurred; the SwAV paper uses 0.5")
    augmentation.add_argument("--degrade-probability", type=float, default=0.3,
                              help="chance that a crop is degraded by Gaussian noise, blur or a lower "
                                   "resolution (one of them, random strength; see swav_data.Degrade); 0 = off")
    augmentation.add_argument("--local-crop-area", type=float, nargs=2, default=list(swav_data.LOCAL_CROP_AREA),
                              metavar=("MIN", "MAX"),
                              help="fraction of the image area a local crop covers, before it is resized to "
                                   f"{swav_data.LOCAL_CROP_SIZE} px; the SwAV paper uses 0.05 0.14")
    augmentation.add_argument("--local-crops", type=int, default=swav_data.NUM_LOCAL_CROPS,
                              help=f"number of local crops per image, besides the {swav_data.NUM_GLOBAL_CROPS} global "
                                   "crops; the SwAV paper's best runs use 6")
    augmentation.add_argument("--degraded-crops", type=int, default=3,
                              help=f"number of extra {swav_data.GLOBAL_CROP_SIZE} px crops per image that are always "
                                   "degraded (swav_data.Degrade); like the local crops they only predict the "
                                   "targets of the global crops; 0 = off")

    swav_settings = parser.add_argument_group("SwAV")
    swav_settings.add_argument("--backbone", choices=swav.BACKBONES, default="resnet9",
                               help="encoder to train from random weights: resnet9 (3.49M parameters, 1024 "
                                    "features) or resnet18-narrow (4.37M parameters, 320 features, zero-padded "
                                    "to 1024 on export)")
    swav_settings.add_argument("--prototypes", type=int, default=300)
    swav_settings.add_argument("--epsilon", type=float, default=0.05, help="Sinkhorn entropy regularisation")
    swav_settings.add_argument("--sinkhorn-iterations", type=int, default=3)
    swav_settings.add_argument("--temperature", type=float, default=0.1, help="softmax temperature of the predictions")
    swav_settings.add_argument("--freeze-prototypes-epochs", type=int, default=1,
                               help="number of initial epochs in which the prototypes are not updated")
    swav_settings.add_argument("--queue-length", type=int, default=0,
                               help="projections of recent batches added to Sinkhorn's input; "
                                    "0 = no queue, otherwise a multiple of --batch-size")
    swav_settings.add_argument("--queue-start-epoch", type=int, default=2,
                               help="epoch in which the queue starts filling; it is used once full")
    swav_settings.add_argument("--mask-ratio", type=float, default=0.3,
                               help="if above 0, every global crop also gets a copy in which this share of its "
                                    f"{swav.MASK_PATCH_SIZE}x{swav.MASK_PATCH_SIZE}-pixel patches is hidden; the "
                                    "copies predict the global crops' targets like the local crops do. 0 = off")
    swav_settings.add_argument("--patch-prototypes", type=int, default=0,
                               help="if above 0 (needs --mask-ratio and resnet9), also train a patch head with this "
                                    "many patch prototypes: each hidden patch of a masked copy predicts the Sinkhorn "
                                    "assignment of the same position in the clean crop (swav.patch_swav_loss). 0 = off")
    swav_settings.add_argument("--patch-weight", type=float, default=1.0,
                               help="weight of the patch loss added to the SwAV loss")
    return parser.parse_args(argv)


def run_config(args, device):
    """Everything needed to repeat this run: all settings plus the library versions."""
    settings = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    return {
        "settings": settings,
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "stable_pretraining": spt.__version__,
    }


def save_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n")


def make_queue(args, device):
    """The feature queue if ``--queue-length`` asks for one, else None."""
    if args.queue_length == 0:
        return None
    return swav.FeatureQueue(args.queue_length, args.batch_size, swav_data.NUM_GLOBAL_CROPS, device)


def make_loss_function(args):
    """The SwAV loss with this run's settings; it takes the crop scores and the queue scores."""
    return functools.partial(
        swav.swav_loss,
        num_global_crops=swav_data.NUM_GLOBAL_CROPS,
        epsilon=args.epsilon,
        num_iterations=args.sinkhorn_iterations,
        temperature=args.temperature,
    )


def make_patch_loss_function(args):
    """The patch loss with this run's Sinkhorn and temperature settings, or None without patch prototypes."""
    if args.patch_prototypes == 0:
        return None
    return functools.partial(
        swav.patch_swav_loss,
        epsilon=args.epsilon,
        num_iterations=args.sinkhorn_iterations,
        temperature=args.temperature,
    )


def is_evaluation_epoch(epoch, args):
    """The last epoch is always evaluated, others every ``--eval-every`` epochs if set."""
    return epoch == args.epochs or (args.eval_every > 0 and epoch % args.eval_every == 0)


def evaluated_model_path(output_dir, epoch):
    """Where ``--keep-evaluated-models`` stores the model of ``epoch``; zero-padded so the files sort."""
    return output_dir / f"model-epoch{epoch:04d}.onnx"


def main(argv=None):
    """Train SwAV as set on the command line and write the run's outputs."""
    args = parse_arguments(argv)
    smallest_area, largest_area = args.local_crop_area
    if not 0 < smallest_area <= largest_area <= 1:
        raise ValueError(f"--local-crop-area {smallest_area} {largest_area} must satisfy 0 < MIN <= MAX <= 1")
    if args.local_crops < 0:
        raise ValueError(f"--local-crops {args.local_crops} must be at least 0")
    if args.degraded_crops < 0:
        raise ValueError(f"--degraded-crops {args.degraded_crops} must be at least 0")
    if not 0 <= args.degrade_probability <= 1:
        raise ValueError(f"--degrade-probability {args.degrade_probability} must lie in [0, 1]")
    if not 0 <= args.mask_ratio < 1:
        raise ValueError(f"--mask-ratio {args.mask_ratio} must lie in [0, 1)")
    if args.patch_prototypes < 0:
        raise ValueError(f"--patch-prototypes {args.patch_prototypes} must be at least 0")
    if args.patch_prototypes > 0 and (args.mask_ratio == 0 or args.backbone != "resnet9"):
        raise ValueError("--patch-prototypes needs --mask-ratio above 0 and the resnet9 backbone")
    if args.flip_average and args.zoom_average:
        raise ValueError("--zoom-average already averages over the mirror images; add --no-zoom-average "
                         "to use --flip-average")
    args.output.mkdir(parents=True, exist_ok=False)
    device = training.resolve_device(args.device)
    training.seed_everything(args.seed)
    # The hidden patches come from a generator of their own, so the augmentations stay the same.
    mask_generator = torch.Generator().manual_seed(args.seed) if args.mask_ratio > 0 else None
    save_json(args.output / "config.json", run_config(args, device))

    loader = swav_data.make_train_loader(args.data, args.batch_size, args.seed, args.num_workers,
                                         args.color_jitter, args.blur_probability, args.local_crop_area,
                                         args.degrade_probability, args.local_crops, args.degraded_crops)
    if len(loader) == 0:
        raise ValueError(f"--batch-size {args.batch_size} is larger than the training set")
    model = swav.SwAVModel(args.prototypes, args.backbone, args.patch_prototypes).to(device)
    queue = make_queue(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    if not 0 <= args.warmup_epochs < args.epochs:
        raise ValueError(f"--warmup-epochs {args.warmup_epochs} must be at least 0 and below --epochs {args.epochs}")
    scheduler = training.make_scheduler(optimizer, args.lr_schedule, args.warmup_epochs * len(loader),
                                        args.epochs * len(loader))
    loss_function = make_loss_function(args)
    patch_loss_function = make_patch_loss_function(args)

    print(f"training on {device}: {args.epochs} epochs of {len(loader)} steps", flush=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        mean_loss = training.train_one_epoch(
            model, loader, optimizer, loss_function, device,
            freeze_prototypes=epoch <= args.freeze_prototypes_epochs,
            queue=queue if epoch >= args.queue_start_epoch else None,
            scheduler=scheduler,
            mask_ratio=args.mask_ratio,
            mask_generator=mask_generator,
            patch_loss_function=patch_loss_function,
            patch_weight=args.patch_weight,
            num_degraded=args.degraded_crops,
        )
        record = {"epoch": epoch, "loss": round(mean_loss, 4), "train_seconds": round(time.time() - epoch_start, 1)}
        if is_evaluation_epoch(epoch, args):
            score = training.export_and_evaluate(model, args.output / "model.onnx", args.data, args.flip_average,
                                                 args.zoom_average)
            record["score"] = round(score, 4)
            if args.keep_evaluated_models:
                shutil.copyfile(args.output / "model.onnx", evaluated_model_path(args.output, epoch))
        history.append(record)
        save_json(args.output / "history.json", history)
        print(json.dumps(record), flush=True)

    torch.save(model.state_dict(), args.output / "checkpoint.pt")


if __name__ == "__main__":
    main()
