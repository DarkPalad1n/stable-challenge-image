"""SwAV (Caron et al., 2020): self-supervised learning by swapping cluster assignments.

Every image is seen as several crops (see ``swav_data.py``). Each crop is embedded by the
backbone, projected onto the unit sphere and compared with a set of learnable prototype
vectors. The training target of a global crop is its soft assignment to the prototypes,
computed with the Sinkhorn-Knopp algorithm so that each batch spreads evenly over all
prototypes. Every other crop of the same image must predict that target: the "swapped
prediction" that gives the method its name.

With small batches, a batch has too few crops to spread evenly over all prototypes.
``FeatureQueue`` then adds the projections of recent batches to Sinkhorn's input, as the
paper does for its small-batch runs.

Optionally (``main.py --mask-ratio``), every global crop also gets a copy with some of its
patches hidden (``mask_patches``). The copy must predict the same targets as the crops it
comes from, so the encoder has to infer the hidden parts from the rest of the image. This
extends SwAV in the spirit of Masked Siamese Networks (Assran et al., 2022), but keeps
SwAV's Sinkhorn targets and needs no teacher network.

Optionally on top (``main.py --patch-prototypes``), the masked copies also predict targets per
position of the ResNet9's last feature map (12 x 12 for a 96-pixel crop): a patch head projects
every position, Sinkhorn assigns the clean crop's positions to patch prototypes, and each hidden
position of the masked copy must predict the assignment of the same position in the clean crop
(``patch_swav_loss``). The copy has the clean crop's geometry, so positions match one to one.
This is SwAV's swapped prediction applied to patches, in the spirit of iBOT (Zhou et al., 2022).

Only ``SwAVModel.backbone`` is exported for the challenge. The projector, the prototypes,
the patch head and the queue exist for the training objective alone.
"""

import math

import stable_pretraining as spt
import torch
import torch.nn.functional as F
from torch import nn

EMBEDDING_DIM = 1024  # the submission's embedding size; smaller backbone outputs are zero-padded on export
PROJECTOR_HIDDEN_DIM = 1024
PROJECTION_DIM = 128

BACKBONES = ("resnet9", "resnet18-narrow", "resnet9-mp")
MP_LEAKY_SLOPE = 0.2  # negative slope of the magnitude-preserving leaky ReLU
MP_RESIDUAL_WEIGHT = 0.3  # share of the residual branch in a magnitude-preserving sum, as in EDM2's encoder
NARROW_RESNET18_WIDTHS = (40, 80, 160, 320)  # channels of the four stages
# stable-pretraining's Resnet9 uses this BatchNorm momentum, so the running statistics follow the last
# backbone pass (see SwAVModel.embed_crops). The narrow ResNet18 uses the same value.
BATCHNORM_MOMENTUM = 0.9
# Side length in pixels of the square patches that mask_patches hides. The ResNet9's last feature map
# has one position per 8x8 pixels (12x12 for a 96-pixel image), so a hidden patch matches one position.
MASK_PATCH_SIZE = 8
RESNET9_MAP_CHANNELS = 256  # channels of the ResNet9's last feature map, before its 2x2 max pooling
PATCH_HIDDEN_DIM = 512  # hidden width of the patch head (1x1 convolutions)
IMAGE_SIZE = 96  # side length in pixels of the challenge images
ZOOM_CROP_SIZES = (96, 80, 64)  # side lengths of the centre crops that ZoomFlipAverage averages over


def mask_patches(images, ratio, generator, return_hidden=False):
    """Copy of ``images`` in which a random share of square patches is set to zero.

    The images are normalised with the ImageNet mean and standard deviation, so zero is the mean
    colour. Every image gets its own patches, and exactly ``round(ratio * num_patches)`` of them,
    so all images of a batch are hidden equally much.

    Args:
        images: Tensor [batch_size, 3, height, width]; height and width multiples of ``MASK_PATCH_SIZE``.
        ratio: Share of the patches to hide, in [0, 1).
        generator: CPU ``torch.Generator`` the patches are drawn from. A generator of its own keeps
            the augmentations, which draw from torch's global generator, unchanged.
        return_hidden: Also return which patches are hidden.

    Returns:
        Tensor of the same shape, device and type; ``images`` itself is left unchanged. With
        ``return_hidden`` also a boolean tensor [batch_size, rows * columns] on the images' device,
        true for the hidden patches, in row-major order (the order of ``SwAVModel``'s patch scores).
    """
    batch_size, _, height, width = images.shape
    rows, columns = height // MASK_PATCH_SIZE, width // MASK_PATCH_SIZE
    if rows * MASK_PATCH_SIZE != height or columns * MASK_PATCH_SIZE != width:
        raise ValueError(f"image size {height}x{width} is not a multiple of {MASK_PATCH_SIZE}")
    num_hidden = round(ratio * rows * columns)
    order = torch.rand(batch_size, rows * columns, generator=generator).argsort(dim=1)
    keep_patches = torch.ones(batch_size, rows * columns).scatter_(1, order[:, :num_hidden], 0.0)
    keep = keep_patches.view(batch_size, 1, rows, columns).repeat_interleave(MASK_PATCH_SIZE, dim=2)
    keep = keep.repeat_interleave(MASK_PATCH_SIZE, dim=3)
    masked = images * keep.to(device=images.device, dtype=images.dtype)
    if return_hidden:
        return masked, (keep_patches == 0).to(images.device)
    return masked


class BasicBlock(nn.Module):
    """ResNet basic block (He et al., 2016): two 3x3 convolutions plus a shortcut."""

    def __init__(self, in_channels, out_channels, stride):
        """Build the block.

        Args:
            in_channels: Channels of the input.
            out_channels: Channels of the output.
            stride: Stride of the first convolution; 2 halves the resolution.
        """
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=BATCHNORM_MOMENTUM),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, 1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=BATCHNORM_MOMENTUM),
        )
        if stride == 1 and in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:  # a 1x1 convolution matches the shape of the residual branch
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels, momentum=BATCHNORM_MOMENTUM),
            )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.residual(x) + self.shortcut(x))


class NarrowResNet18(nn.Module):
    """The ResNet18 layout with narrower stages, for 96-pixel images and the 20 MiB cap.

    A standard ResNet18 (stages of 64-512 channels, 11.2M parameters, about 43 MiB) is over the
    cap, and its 7x7 stride-2 stem with max pooling shrinks a 96-pixel image to a quarter at once.
    This version keeps the four stages of two basic blocks each, with ``NARROW_RESNET18_WIDTHS``
    channels (4.37M parameters, about 16.7 MiB), starts with a 3x3 stride-1 convolution as
    ResNets for small images do, and ends with global average pooling. Weights start at random.
    """

    def __init__(self, widths=NARROW_RESNET18_WIDTHS):
        """Build the network.

        Args:
            widths: Channels of the four stages; the output has ``widths[-1]`` features.
        """
        super().__init__()
        layers = [nn.Conv2d(3, widths[0], 3, 1, padding=1, bias=False),
                  nn.BatchNorm2d(widths[0], momentum=BATCHNORM_MOMENTUM),
                  nn.ReLU()]
        in_channels = widths[0]
        for stage, width in enumerate(widths):
            layers += [BasicBlock(in_channels, width, stride=1 if stage == 0 else 2), BasicBlock(width, width, 1)]
            in_channels = width
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
        self.layers = nn.Sequential(*layers)
        self.output_dim = widths[-1]

    def forward(self, images):
        return self.layers(images)


class MPConv2d(nn.Module):
    """Convolution without bias whose filters are zero-centred and of unit L2 length, so it preserves magnitudes.

    Each output channel sums its inputs with a filter of mean 0 and length 1. For inputs of unit
    variance that are uncorrelated, the outputs then have unit variance as well, which is what
    BatchNorm otherwise enforces. The forward pass normalises the filters, so the output does not
    depend on the stored length; ``normalize_`` also rescales the stored filters before each
    training step ("forced weight normalisation", Karras et al., 2024), so the optimiser's steps keep
    the same relative size throughout training.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.padding = kernel_size // 2
        self.normalize_()

    def normalized_weight(self):
        centred = self.weight - self.weight.mean(dim=(1, 2, 3), keepdim=True)
        return F.normalize(centred.flatten(1), dim=1).view_as(self.weight)

    @torch.no_grad()
    def normalize_(self):
        self.weight.copy_(self.normalized_weight())

    def forward(self, x):
        return F.conv2d(x, self.normalized_weight(), padding=self.padding)


def mp_leaky_relu(x):
    """Leaky ReLU scaled so that a standard normal input keeps unit second moment."""
    return F.leaky_relu(x, MP_LEAKY_SLOPE) / math.sqrt((1 + MP_LEAKY_SLOPE ** 2) / 2)


class MPLeakyReLU(nn.Module):
    def forward(self, x):
        return mp_leaky_relu(x)


class MPResidualBlock(nn.Module):
    """stable-pretraining's ResNet9 residual block with BatchNorm and ReLU swapped for magnitude-preserving layers.

    The shortcut and the residual branch are combined by a weighted sum whose weights have unit
    squared sum, so two uncorrelated inputs of unit variance give an output of unit variance.
    """

    def __init__(self, channels):
        super().__init__()
        self.conv_res1 = MPConv2d(channels, channels)
        self.conv_res2 = MPConv2d(channels, channels)

    def forward(self, x):
        out = mp_leaky_relu(self.conv_res2(mp_leaky_relu(self.conv_res1(x))))
        weight = MP_RESIDUAL_WEIGHT
        return ((1 - weight) * x + weight * out) / math.sqrt((1 - weight) ** 2 + weight ** 2)


class MPResnet9(nn.Module):
    """stable-pretraining's ResNet9 with every BatchNorm and ReLU swapped for magnitude-preserving layers.

    Same layers, channels, pooling and final 1024 x 1024 linear layer as ``spt.backbone.Resnet9``
    (same ``conv`` and ``fc`` attributes, so ``SwAVModel.backbone_with_map`` works unchanged), but:
    each convolution plus BatchNorm becomes an ``MPConv2d``, each ReLU a leaky ReLU scaled to keep
    magnitudes, and each residual sum a magnitude-preserving weighted sum. The idea follows the
    magnitude-preserving layers of EDM2 (Karras et al., 2024). Without BatchNorm, an image's
    embedding never depends on the other images of its batch, in training as in evaluation.
    """

    def __init__(self, output_dim=EMBEDDING_DIM):
        super().__init__()
        self.conv = nn.Sequential(
            MPConv2d(3, 64), MPLeakyReLU(),
            MPConv2d(64, 128), MPLeakyReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            MPResidualBlock(128),
            MPConv2d(128, 256), MPLeakyReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            MPConv2d(256, 256), MPLeakyReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            MPResidualBlock(256),
            nn.AdaptiveMaxPool2d((2, 2)),
        )
        self.fc = nn.Linear(1024, output_dim)

    def forward(self, images):
        return self.fc(self.conv(images).flatten(1))


def make_backbone(name):
    """Build a randomly initialised backbone and return it with its output size.

    Args:
        name: One of ``BACKBONES``: "resnet9" (stable-pretraining's ResNet9, 1024 features),
            "resnet18-narrow" (``NarrowResNet18``, 320 features) or "resnet9-mp" (``MPResnet9``,
            the ResNet9 with magnitude-preserving layers instead of BatchNorm, 1024 features).
    """
    if name == "resnet9":
        return spt.backbone.Resnet9(EMBEDDING_DIM, 3), EMBEDDING_DIM
    if name == "resnet9-mp":
        return MPResnet9(), EMBEDDING_DIM
    if name == "resnet18-narrow":
        backbone = NarrowResNet18()
        return backbone, backbone.output_dim
    raise ValueError(f"unknown backbone {name!r}, expected one of {BACKBONES}")


class FlipAverage(nn.Module):
    """An encoder whose output is the mean of its outputs for an image and the image mirrored left-right.

    Training flips half of all crops horizontally, so the encoder should give both the same embedding;
    averaging the two evens out where it does not quite. ``main.py --flip-average`` exports the backbone
    wrapped in this. The weights are unchanged; inference takes two passes.
    """

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, images):
        return (self.encoder(images) + self.encoder(torch.flip(images, dims=[3]))) / 2


class ZoomFlipAverage(nn.Module):
    """An encoder whose output is the mean over centre crops of an image, enlarged to full size, and their mirror images.

    With the default sizes there are six views: the image, its centre crops of 80 and 64 pixels (the
    middle 69 % and 44 % of its area) enlarged to 96 pixels, and each of the three mirrored left-right.
    Training shows the encoder global crops of 14 to 100 % of the image area at 96 pixels, so the
    enlarged centre crops are views it knows. ``main.py --zoom-average`` exports the backbone wrapped in
    this. The weights are unchanged; inference takes six passes.
    """

    def __init__(self, encoder, crop_sizes=ZOOM_CROP_SIZES, image_size=IMAGE_SIZE):
        super().__init__()
        self.encoder, self.crop_sizes, self.image_size = encoder, tuple(crop_sizes), image_size

    def forward(self, images):
        embeddings = []
        for size in self.crop_sizes:
            start = (self.image_size - size) // 2
            view = images[:, :, start:start + size, start:start + size]
            if size != self.image_size:
                # A scale factor instead of an output size: with an output size, the ONNX export cannot
                # infer the map size that the ResNet9's adaptive pooling needs. Both resize the same way.
                view = F.interpolate(view, scale_factor=self.image_size / size, mode="bilinear", align_corners=False)
            embeddings += [self.encoder(view), self.encoder(torch.flip(view, dims=[3]))]
        return torch.stack(embeddings).mean(dim=0)


class SwAVModel(nn.Module):
    """Backbone followed by a projection head and the prototypes."""

    def __init__(self, num_prototypes, backbone="resnet9", num_patch_prototypes=0):
        """Build the model.

        Args:
            num_prototypes: Number of prototype vectors (the "clusters" crops are assigned to).
            backbone: Name of the backbone, see ``make_backbone``. It is built first, so with the
                same seed it starts from the same weights as ``make_random_init.py`` exports.
            num_patch_prototypes: If above 0, also build a patch head and this many patch
                prototypes (see ``patch_scores``); ResNet9 only. They are built last, so the
                other modules start from the same weights as without them.
        """
        super().__init__()
        self.backbone, backbone_dim = make_backbone(backbone)
        self.projector = nn.Sequential(
            nn.Linear(backbone_dim, PROJECTOR_HIDDEN_DIM),
            nn.BatchNorm1d(PROJECTOR_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(PROJECTOR_HIDDEN_DIM, PROJECTION_DIM),
        )
        self.prototypes = nn.Linear(PROJECTION_DIM, num_prototypes, bias=False)
        self.patch_projector = None
        self.patch_prototypes = None
        if num_patch_prototypes > 0:
            if backbone not in ("resnet9", "resnet9-mp"):
                raise ValueError(f"patch prototypes need a resnet9 backbone, not {backbone!r}")
            self.patch_projector = nn.Sequential(
                nn.Conv2d(RESNET9_MAP_CHANNELS, PATCH_HIDDEN_DIM, 1),
                nn.BatchNorm2d(PATCH_HIDDEN_DIM),
                nn.ReLU(),
                nn.Conv2d(PATCH_HIDDEN_DIM, PROJECTION_DIM, 1),
            )
            self.patch_prototypes = nn.Linear(PROJECTION_DIM, num_patch_prototypes, bias=False)
        self.normalize_prototypes()

    @torch.no_grad()
    def normalize_prototypes(self):
        """Rescale every prototype (and patch prototype) to unit length. Call this before each training step."""
        self.prototypes.weight.copy_(F.normalize(self.prototypes.weight, dim=1))
        if self.patch_prototypes is not None:
            self.patch_prototypes.weight.copy_(F.normalize(self.patch_prototypes.weight, dim=1))

    def normalize_weights(self):
        """Rescale the prototypes and the filters of magnitude-preserving convolutions. Call this before each training step.

        Only ``MPResnet9`` has such filters; for the other backbones this is ``normalize_prototypes``.
        """
        self.normalize_prototypes()
        for module in self.backbone.modules():
            if isinstance(module, MPConv2d):
                module.normalize_()

    def backbone_with_map(self, images):
        """The ResNet9's output and its last feature map [batch, 256, height / 8, width / 8].

        Runs the same layers as ``self.backbone(images)``, so the output is the same; it only
        keeps the map before the final 2x2 max pooling.
        """
        layers = self.backbone.conv
        feature_map = layers[:-1](images)
        return self.backbone.fc(layers[-1](feature_map).flatten(1)), feature_map

    def patch_scores(self, feature_maps):
        """Project every position of the feature maps onto the unit sphere and score it against the patch prototypes.

        Args:
            feature_maps: Tensor [batch, 256, rows, columns] from ``backbone_with_map``.

        Returns:
            Tensor [batch, rows * columns, num_patch_prototypes] of cosine similarities, positions in
            row-major order.
        """
        projections = self.patch_projector(feature_maps).flatten(2).transpose(1, 2)
        return self.patch_prototypes(F.normalize(projections, dim=2))

    def embed_crops(self, crops, num_masked=0, map_indices=()):
        """Embed all crops with the backbone, one backbone pass per crop resolution.

        The smallest resolution goes first. The backbones' BatchNorm layers use
        ``momentum=0.9``, so their running statistics, which the exported model uses,
        come almost entirely from the last pass. Ending on the global crops keeps those
        statistics at the 96-pixel resolution the evaluator uses. Masked crops get a pass
        of their own before the unmasked crops of their resolution, so the exported
        statistics never come from masked images.

        Args:
            crops: List of crop batches, each of shape [batch_size, 3, size, size].
            num_masked: How many trailing entries of ``crops`` are masked (``mask_patches``).
            map_indices: Indices of the crops whose last feature map is wanted (ResNet9 only).
                Passes that hold one of them run ``backbone_with_map``, which gives the same
                embeddings, so the passes and their order stay the same.

        Returns:
            Tensor of shape [num_crops * batch_size, backbone output size], in the order of ``crops``,
            and a dict from each index of ``map_indices`` to that crop's feature map.
        """
        def pass_key(index):  # sorts by resolution, and masked crops before unmasked ones
            return crops[index].shape[-1], index < len(crops) - num_masked

        embeddings_per_crop = [None] * len(crops)
        feature_maps = {}
        for key in sorted({pass_key(index) for index in range(len(crops))}):
            crop_indices = [index for index in range(len(crops)) if pass_key(index) == key]
            images = torch.cat([crops[index] for index in crop_indices])
            if any(index in map_indices for index in crop_indices):
                embeddings, maps = self.backbone_with_map(images)
                for index, crop_map in zip(crop_indices, maps.chunk(len(crop_indices))):
                    if index in map_indices:
                        feature_maps[index] = crop_map
            else:
                embeddings = self.backbone(images)
            for index, crop_embeddings in zip(crop_indices, embeddings.chunk(len(crop_indices))):
                embeddings_per_crop[index] = crop_embeddings
        return torch.cat(embeddings_per_crop), feature_maps

    def forward(self, crops, num_masked=0, num_global=0):
        """Project every crop onto the unit sphere and score it against every prototype.

        All crops go through the projector together, so its BatchNorm sees global and
        local crops alike, as in the original implementation.

        Args:
            crops: List of crop batches as yielded by ``swav_data.make_train_loader``,
                optionally followed by ``num_masked`` masked copies of global crops.
            num_masked: See ``embed_crops``.
            num_global: If above 0 (needs the patch head), also return patch scores for the first
                ``num_global`` crops and for the masked crops; the i-th masked crop must be the
                masked copy of the i-th crop.

        Returns:
            Two lists with one entry per crop, in the order of ``crops``:
            projections, each of shape [batch_size, PROJECTION_DIM] and of unit length;
            scores, each of shape [batch_size, num_prototypes]. Scores are cosine
            similarities, so they lie in [-1, 1]. With ``num_global`` a third entry: the patch
            scores (``patch_scores``) of the first ``num_global`` crops followed by those of the
            masked crops.
        """
        batch_size = crops[0].shape[0]
        map_indices = ()
        if num_global > 0:
            map_indices = tuple(range(num_global)) + tuple(range(len(crops) - num_masked, len(crops)))
        embeddings, feature_maps = self.embed_crops(crops, num_masked, map_indices)
        projections = F.normalize(self.projector(embeddings), dim=1)
        crop_scores = self.prototypes(projections)
        outputs = list(projections.split(batch_size)), list(crop_scores.split(batch_size))
        if num_global == 0:
            return outputs
        patch_scores = self.patch_scores(torch.cat([feature_maps[index] for index in map_indices]))
        return *outputs, list(patch_scores.split(batch_size))


class FeatureQueue:
    """Projections of the global crops from the most recent batches, newest first.

    Their scores are prepended to the batch's scores before Sinkhorn-Knopp, so the even
    spread over the prototypes is enforced over many more crops than one batch holds.
    The stored projections are re-scored with the current prototypes at every step;
    they never receive gradients.
    """

    def __init__(self, length, batch_size, num_global_crops, device):
        """Create an empty queue.

        Args:
            length: Number of projections kept per global crop. Must be a positive
                multiple of ``batch_size``, so whole batches enter and leave.
            batch_size: Number of images per training batch.
            num_global_crops: Number of leading crops whose projections are stored.
            device: Device the projections live on.
        """
        if length <= 0 or length % batch_size != 0:
            raise ValueError(f"queue length {length} must be a positive multiple of the batch size {batch_size}")
        self.length = length
        self.num_global_crops = num_global_crops
        self.projections = torch.zeros(num_global_crops, length, PROJECTION_DIM, device=device)
        self.num_stored = 0

    @property
    def is_full(self):
        """True once ``length`` projections are stored; only a full queue is used."""
        return self.num_stored == self.length

    @torch.no_grad()
    def scores(self, prototypes):
        """Score the stored projections against the current prototypes.

        Returns:
            One tensor of shape [length, num_prototypes] per global crop.
        """
        return [prototypes(projections) for projections in self.projections]

    @torch.no_grad()
    def push(self, crop_projections):
        """Store the global crops' projections of this batch and drop the oldest batch.

        Args:
            crop_projections: Projections per crop as returned by ``SwAVModel.forward``,
                global crops first.
        """
        newest = torch.stack(crop_projections[:self.num_global_crops])
        batch_size = newest.shape[1]
        self.projections = torch.cat([newest, self.projections[:, :-batch_size]], dim=1)
        self.num_stored = min(self.num_stored + batch_size, self.length)


@torch.no_grad()
def sinkhorn(scores, epsilon, num_iterations):
    """Turn prototype scores into soft assignments that use all prototypes equally.

    Solves SwAV's entropy-regularised transport problem (paper, eq. 3) with the
    Sinkhorn-Knopp algorithm. The computation runs in log space, so a small ``epsilon``
    cannot overflow ``exp``. No gradient flows through the result: it is a target.

    Args:
        scores: Tensor of shape [batch_size, num_prototypes], crop-prototype similarities.
        epsilon: Entropy regularisation; smaller values give sharper assignments.
        num_iterations: Number of normalisation rounds (3 in the paper).

    Returns:
        Tensor of shape [batch_size, num_prototypes]. Each row is a probability
        distribution over the prototypes, and the columns are balanced: every prototype
        receives about batch_size / num_prototypes of the mass (exactly in the limit).
    """
    batch_size, num_prototypes = scores.shape
    log_assignments = scores.float() / epsilon
    for _ in range(num_iterations):
        # Give every prototype the same total mass, 1 / num_prototypes ...
        log_assignments -= torch.logsumexp(log_assignments, dim=0, keepdim=True) + math.log(num_prototypes)
        # ... and every crop the same total mass, 1 / batch_size.
        log_assignments -= torch.logsumexp(log_assignments, dim=1, keepdim=True) + math.log(batch_size)
    return torch.exp(log_assignments + math.log(batch_size))


def swav_loss(crop_scores, num_global_crops, epsilon, num_iterations, temperature, queue_scores=None):
    """SwAV's swapped-prediction loss (paper, eq. 1 and 2).

    Targets come from the global crops only; the paper found that targets from small crops
    hurt transfer. Each target is predicted by every other crop of the same image, global
    or local. With 2 global and 4 local crops this gives 2 x 5 = 10 cross-entropy terms,
    and the loss is their mean. Masked copies of the global crops (``mask_patches``),
    appended after the local crops, are further predictors: with two of them, 2 x 7 = 14 terms.

    Args:
        crop_scores: Scores per crop as returned by ``SwAVModel.forward``, global crops first.
        num_global_crops: How many leading entries of ``crop_scores`` are global crops.
        epsilon: Sinkhorn entropy regularisation.
        num_iterations: Sinkhorn normalisation rounds.
        temperature: Softmax temperature of the predictions.
        queue_scores: Optional output of ``FeatureQueue.scores``. If given, Sinkhorn runs
            on the queue's scores followed by the batch's, and only the batch's
            assignments are kept as targets.

    Returns:
        Scalar tensor.
    """
    batch_size = crop_scores[0].shape[0]
    cross_entropies = []
    for target_index in range(num_global_crops):
        sinkhorn_input = crop_scores[target_index]
        if queue_scores is not None:
            sinkhorn_input = torch.cat([queue_scores[target_index], sinkhorn_input])
        targets = sinkhorn(sinkhorn_input, epsilon, num_iterations)[-batch_size:]
        for predictor_index, scores in enumerate(crop_scores):
            if predictor_index == target_index:
                continue
            log_predictions = F.log_softmax(scores / temperature, dim=1)
            cross_entropies.append(-(targets * log_predictions).sum(dim=1).mean())
    return torch.stack(cross_entropies).mean()


def patch_swav_loss(patch_scores, hidden, epsilon, num_iterations, temperature):
    """Swapped prediction per patch: hidden positions of a masked copy predict the clean crop's assignments.

    For every clean global crop, Sinkhorn assigns all its positions in the batch (batch_size x 144
    for a 96-pixel crop) to the patch prototypes, spreading them evenly. Each position that is
    hidden in the masked copy must predict the assignment of the same position in the clean crop.
    The loss is the mean cross-entropy over the hidden positions, averaged over the global crops.

    Args:
        patch_scores: Third output of ``SwAVModel.forward``: patch scores of the clean global crops,
            then those of their masked copies in the same order, each [batch_size, positions, K].
        hidden: One boolean tensor [batch_size, positions] per masked copy, from
            ``mask_patches(..., return_hidden=True)``.
        epsilon: Sinkhorn entropy regularisation.
        num_iterations: Sinkhorn normalisation rounds.
        temperature: Softmax temperature of the predictions.

    Returns:
        Scalar tensor.
    """
    num_global = len(hidden)
    cross_entropies = []
    for clean, masked, hidden_positions in zip(patch_scores[:num_global], patch_scores[num_global:], hidden):
        num_prototypes = clean.shape[-1]
        targets = sinkhorn(clean.reshape(-1, num_prototypes), epsilon, num_iterations)
        log_predictions = F.log_softmax(masked.reshape(-1, num_prototypes) / temperature, dim=1)
        per_position = -(targets * log_predictions).sum(dim=1)
        cross_entropies.append(per_position[hidden_positions.reshape(-1)].mean())
    return torch.stack(cross_entropies).mean()
