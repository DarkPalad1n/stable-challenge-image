"""Checks for the SwAV core: Sinkhorn assignments, model outputs, the feature queue and the loss."""

import os

import pytest
import torch
import torch.nn.functional as F

import swav
from export_onnx import export_onnx

BATCH_SIZE, NUM_PROTOTYPES = 8, 5
NUM_GLOBAL_CROPS, NUM_LOCAL_CROPS = 2, 4
EPSILON, NUM_ITERATIONS, TEMPERATURE = 0.05, 3, 0.1
SUBMISSION_SIZE_CAP_BYTES = 20 * 1024 * 1024


def random_scores(seed, batch_size=BATCH_SIZE, num_prototypes=NUM_PROTOTYPES):
    """Cosine-similarity-like scores in [-1, 1]."""
    return torch.rand(batch_size, num_prototypes, generator=torch.Generator().manual_seed(seed)) * 2 - 1


def reference_sinkhorn(scores, epsilon, num_iterations):
    """Single-process version of distributed_sinkhorn from facebookresearch/swav (main_swav.py)."""
    assignments = torch.exp(scores.double() / epsilon).t()  # [num_prototypes, batch_size]
    num_prototypes, batch_size = assignments.shape
    assignments /= assignments.sum()
    for _ in range(num_iterations):
        assignments /= assignments.sum(dim=1, keepdim=True)
        assignments /= num_prototypes
        assignments /= assignments.sum(dim=0, keepdim=True)
        assignments /= batch_size
    assignments *= batch_size
    return assignments.t()


def random_crops(batch_size=4):
    """Two 96-pixel global crops followed by four 48-pixel local crops."""
    generator = torch.Generator().manual_seed(0)
    global_crops = [torch.randn(batch_size, 3, 96, 96, generator=generator) for _ in range(NUM_GLOBAL_CROPS)]
    local_crops = [torch.randn(batch_size, 3, 48, 48, generator=generator) for _ in range(NUM_LOCAL_CROPS)]
    return global_crops + local_crops


def test_sinkhorn_rows_are_probability_distributions():
    assignments = swav.sinkhorn(random_scores(0), EPSILON, NUM_ITERATIONS)
    assert (assignments >= 0).all()
    torch.testing.assert_close(assignments.sum(dim=1), torch.ones(BATCH_SIZE))


def test_sinkhorn_balances_prototypes_when_converged():
    assignments = swav.sinkhorn(random_scores(0), EPSILON, num_iterations=500)
    expected_mass_per_prototype = torch.full((NUM_PROTOTYPES,), BATCH_SIZE / NUM_PROTOTYPES)
    torch.testing.assert_close(assignments.sum(dim=0), expected_mass_per_prototype, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("num_iterations", [1, 3, 10])
def test_sinkhorn_matches_original_swav_implementation(num_iterations):
    scores = random_scores(1)
    expected = reference_sinkhorn(scores, EPSILON, num_iterations).float()
    torch.testing.assert_close(swav.sinkhorn(scores, EPSILON, num_iterations), expected, rtol=1e-4, atol=1e-6)


def test_sinkhorn_stays_finite_for_tiny_epsilon():
    # exp(1 / 0.001) overflows float32; the log-space computation must not.
    assignments = swav.sinkhorn(random_scores(2), epsilon=0.001, num_iterations=NUM_ITERATIONS)
    assert torch.isfinite(assignments).all()


def test_sinkhorn_output_carries_no_gradient():
    scores = random_scores(3).requires_grad_()
    assert not swav.sinkhorn(scores, EPSILON, NUM_ITERATIONS).requires_grad


def random_projections(seed, batch_size=BATCH_SIZE):
    """Unit-length projections for every crop, global crops first, as SwAVModel.forward returns them."""
    generator = torch.Generator().manual_seed(seed)
    return [F.normalize(torch.randn(batch_size, swav.PROJECTION_DIM, generator=generator), dim=1)
            for _ in range(NUM_GLOBAL_CROPS + NUM_LOCAL_CROPS)]


def test_model_returns_projections_and_cosine_scores_for_every_crop():
    model = swav.SwAVModel(NUM_PROTOTYPES)
    crop_projections, crop_scores = model(random_crops(batch_size=4))
    num_crops = NUM_GLOBAL_CROPS + NUM_LOCAL_CROPS
    assert [tuple(projections.shape) for projections in crop_projections] == [(4, swav.PROJECTION_DIM)] * num_crops
    for projections in crop_projections:
        torch.testing.assert_close(projections.norm(dim=1), torch.ones(4))
    assert [tuple(scores.shape) for scores in crop_scores] == [(4, NUM_PROTOTYPES)] * num_crops
    assert all(scores.abs().max() <= 1 + 1e-5 for scores in crop_scores)


@pytest.mark.parametrize("backbone", swav.BACKBONES)
def test_backbone_sees_global_crops_last(backbone):
    model = swav.SwAVModel(NUM_PROTOTYPES, backbone)
    resolutions_seen = []
    model.backbone.register_forward_hook(lambda module, inputs, output: resolutions_seen.append(inputs[0].shape[-1]))
    model(random_crops())
    assert resolutions_seen == [48, 96]


@pytest.mark.parametrize("backbone", swav.BACKBONES)
def test_masked_crops_get_their_own_pass_before_the_unmasked_global_crops(backbone):
    # The exported BatchNorm statistics come from the last pass, so it must hold the unmasked global crops only.
    model = swav.SwAVModel(NUM_PROTOTYPES, backbone)
    passes = []
    model.backbone.register_forward_hook(lambda module, inputs, output: passes.append(inputs[0]))
    crops = random_crops()
    masked = [swav.mask_patches(crop, 0.5, torch.Generator().manual_seed(0)) for crop in crops[:NUM_GLOBAL_CROPS]]
    model(crops + masked, num_masked=len(masked))
    assert [batch.shape[-1] for batch in passes] == [48, 96, 96]
    torch.testing.assert_close(passes[1], torch.cat(masked))
    torch.testing.assert_close(passes[2], torch.cat(crops[:NUM_GLOBAL_CROPS]))


def test_masked_crops_get_scores_in_input_order():
    model = swav.SwAVModel(NUM_PROTOTYPES).eval()
    crops = random_crops()
    masked = [swav.mask_patches(crop, 0.5, torch.Generator().manual_seed(0)) for crop in crops[:NUM_GLOBAL_CROPS]]
    _, scores_with_masked = model(crops + masked, num_masked=len(masked))
    _, scores_without = model(crops)
    assert len(scores_with_masked) == len(crops) + len(masked)
    for with_masked, without in zip(scores_with_masked, scores_without):  # eval mode: no batch statistics
        torch.testing.assert_close(with_masked, without)
    _, masked_alone = model(masked)
    torch.testing.assert_close(torch.cat(scores_with_masked[len(crops):]), torch.cat(masked_alone))


@pytest.mark.parametrize("ratio", [0.3, 0.6])
def test_mask_hides_the_given_share_of_patches_in_every_image(ratio):
    images = torch.randn(4, 3, 96, 96) + 5  # no pixel is zero before masking
    masked = swav.mask_patches(images, ratio, torch.Generator().manual_seed(0))
    patches = masked.view(4, 3, 12, swav.MASK_PATCH_SIZE, 12, swav.MASK_PATCH_SIZE)
    hidden = (patches == 0).all(dim=(1, 3, 5))  # [4, 12, 12]
    assert hidden.sum(dim=(1, 2)).tolist() == [round(ratio * 144)] * 4
    visible = ~hidden[:, None, :, None, :, None].expand_as(patches)
    torch.testing.assert_close(patches[visible], images.view_as(patches)[visible])
    assert not torch.equal(hidden[0], hidden[1])  # every image gets its own patches


def test_mask_leaves_its_input_unchanged_and_repeats_with_the_same_generator():
    images = torch.randn(2, 3, 48, 48)
    original = images.clone()
    first = swav.mask_patches(images, 0.5, torch.Generator().manual_seed(1))
    second = swav.mask_patches(images, 0.5, torch.Generator().manual_seed(1))
    torch.testing.assert_close(images, original)
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(swav.mask_patches(images, 0.0, torch.Generator()), images)


def test_mask_does_not_draw_from_the_global_generator():
    # The augmentations draw from torch's global generator; masking must leave their random numbers unchanged.
    state = torch.get_rng_state()
    swav.mask_patches(torch.randn(2, 3, 96, 96, generator=torch.Generator()), 0.5, torch.Generator().manual_seed(0))
    assert torch.equal(torch.get_rng_state(), state)


def test_mask_rejects_images_that_do_not_split_into_patches():
    with pytest.raises(ValueError, match="multiple"):
        swav.mask_patches(torch.randn(1, 3, 50, 50), 0.5, torch.Generator())


def test_loss_counts_masked_copies_as_predictors_only():
    # 2 global, 4 local and 2 masked crops: targets from the 2 global crops, each predicted by the 7 others.
    crop_scores = [random_scores(seed) for seed in range(NUM_GLOBAL_CROPS + NUM_LOCAL_CROPS + 2)]

    def cross_entropy(target_index, predictor_index):
        targets = swav.sinkhorn(crop_scores[target_index], EPSILON, NUM_ITERATIONS)
        log_predictions = F.log_softmax(crop_scores[predictor_index] / TEMPERATURE, dim=1)
        return -(targets * log_predictions).sum(dim=1).mean()

    pairs = [(target, predictor) for target in range(NUM_GLOBAL_CROPS) for predictor in range(len(crop_scores))
             if predictor != target]
    assert len(pairs) == 14
    expected = torch.stack([cross_entropy(*pair) for pair in pairs]).mean()
    loss = swav.swav_loss(crop_scores, NUM_GLOBAL_CROPS, EPSILON, NUM_ITERATIONS, TEMPERATURE)
    torch.testing.assert_close(loss, expected)


def test_prototypes_have_unit_length_after_normalisation():
    model = swav.SwAVModel(NUM_PROTOTYPES)
    with torch.no_grad():
        model.prototypes.weight.mul_(3.0)
    model.normalize_prototypes()
    torch.testing.assert_close(model.prototypes.weight.norm(dim=1), torch.ones(NUM_PROTOTYPES))


NUM_PATCH_PROTOTYPES = 16


def masked_copies(crops, ratio=0.3):
    """Masked copies of the global crops and their hidden positions."""
    generator = torch.Generator().manual_seed(0)
    masked, hidden = zip(*[swav.mask_patches(crop, ratio, generator, return_hidden=True)
                           for crop in crops[:NUM_GLOBAL_CROPS]])
    return list(masked), list(hidden)


def test_mask_returns_exactly_the_patches_it_hides():
    images = torch.randn(4, 3, 96, 96) + 5  # no pixel is zero before masking
    masked, hidden = swav.mask_patches(images, 0.3, torch.Generator().manual_seed(0), return_hidden=True)
    torch.testing.assert_close(masked, swav.mask_patches(images, 0.3, torch.Generator().manual_seed(0)))
    patches = masked.view(4, 3, 12, swav.MASK_PATCH_SIZE, 12, swav.MASK_PATCH_SIZE)
    zeroed = (patches == 0).all(dim=(1, 3, 5)).view(4, 144)  # row-major, like the patch scores
    assert hidden.dtype == torch.bool and torch.equal(hidden, zeroed)


def test_backbone_with_map_gives_the_backbone_output_and_the_last_map():
    model = swav.SwAVModel(NUM_PROTOTYPES).eval()
    images = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        embeddings, feature_map = model.backbone_with_map(images)
        torch.testing.assert_close(embeddings, model.backbone(images))
    assert feature_map.shape == (2, swav.RESNET9_MAP_CHANNELS, 12, 12)


def test_patch_head_leaves_the_other_starting_weights_unchanged():
    torch.manual_seed(0)
    plain = swav.SwAVModel(NUM_PROTOTYPES).state_dict()
    torch.manual_seed(0)
    with_patches = swav.SwAVModel(NUM_PROTOTYPES, num_patch_prototypes=NUM_PATCH_PROTOTYPES).state_dict()
    assert set(plain) < set(with_patches)
    for name, value in plain.items():
        torch.testing.assert_close(with_patches[name], value)


def test_patch_scores_are_cosine_scores_per_position_and_leave_the_crop_scores_unchanged():
    model = swav.SwAVModel(NUM_PROTOTYPES, num_patch_prototypes=NUM_PATCH_PROTOTYPES).eval()
    crops = random_crops()
    masked, _ = masked_copies(crops)
    with torch.no_grad():
        projections, scores, patch_scores = model(crops + masked, len(masked), NUM_GLOBAL_CROPS)
        plain_projections, plain_scores = model(crops + masked, len(masked))
    assert [tuple(patch.shape) for patch in patch_scores] == [(4, 144, NUM_PATCH_PROTOTYPES)] * 4
    assert all(patch.abs().max() <= 1 + 1e-5 for patch in patch_scores)
    for with_patches, without in zip(projections + scores, plain_projections + plain_scores):
        torch.testing.assert_close(with_patches, without)


def test_patch_scores_come_from_the_global_crops_then_their_masked_copies():
    model = swav.SwAVModel(NUM_PROTOTYPES, num_patch_prototypes=NUM_PATCH_PROTOTYPES).eval()
    crops = random_crops()
    masked, _ = masked_copies(crops)
    with torch.no_grad():
        _, _, patch_scores = model(crops + masked, len(masked), NUM_GLOBAL_CROPS)
        for scores, images in zip(patch_scores, crops[:NUM_GLOBAL_CROPS] + masked):
            torch.testing.assert_close(scores, model.patch_scores(model.backbone_with_map(images)[1]))


def test_masked_crops_keep_their_own_pass_with_patch_outputs():
    # Same pass order as without patch outputs: local crops, masked copies, then the clean global crops.
    model = swav.SwAVModel(NUM_PROTOTYPES, num_patch_prototypes=NUM_PATCH_PROTOTYPES)
    passes = []
    model.backbone.conv.register_forward_hook(lambda module, inputs, output: passes.append(inputs[0]))
    first_layers = model.backbone.conv[0]
    first_layers.register_forward_hook(lambda module, inputs, output: passes.append(inputs[0]))
    crops = random_crops()
    masked, _ = masked_copies(crops)
    model(crops + masked, len(masked), NUM_GLOBAL_CROPS)
    assert [batch.shape[-1] for batch in passes] == [48, 48, 96, 96]  # 48: both hooks; 96: first layer only
    torch.testing.assert_close(passes[2], torch.cat(masked))
    torch.testing.assert_close(passes[3], torch.cat(crops[:NUM_GLOBAL_CROPS]))


def test_patch_prototypes_have_unit_length_after_normalisation():
    model = swav.SwAVModel(NUM_PROTOTYPES, num_patch_prototypes=NUM_PATCH_PROTOTYPES)
    with torch.no_grad():
        model.patch_prototypes.weight.mul_(3.0)
    model.normalize_prototypes()
    torch.testing.assert_close(model.patch_prototypes.weight.norm(dim=1), torch.ones(NUM_PATCH_PROTOTYPES))


def test_patch_prototypes_need_the_resnet9():
    with pytest.raises(ValueError, match="resnet9"):
        swav.SwAVModel(NUM_PROTOTYPES, "resnet18-narrow", num_patch_prototypes=NUM_PATCH_PROTOTYPES)


def random_patch_scores(seed, batch_size=4, positions=144):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(batch_size, positions, NUM_PATCH_PROTOTYPES, generator=generator) * 2 - 1


def test_patch_loss_is_the_cross_entropy_at_the_hidden_positions():
    patch_scores = [random_patch_scores(seed) for seed in range(4)]
    _, hidden = masked_copies(random_crops())
    expected = []
    for clean, masked, hidden_positions in zip(patch_scores[:2], patch_scores[2:], hidden):
        targets = swav.sinkhorn(clean.reshape(-1, NUM_PATCH_PROTOTYPES), EPSILON, NUM_ITERATIONS)
        log_predictions = F.log_softmax(masked.reshape(-1, NUM_PATCH_PROTOTYPES) / TEMPERATURE, dim=1)
        per_position = -(targets * log_predictions).sum(dim=1)
        expected.append(per_position[hidden_positions.reshape(-1)].mean())
    loss = swav.patch_swav_loss(patch_scores, hidden, EPSILON, NUM_ITERATIONS, TEMPERATURE)
    torch.testing.assert_close(loss, torch.stack(expected).mean())


def test_patch_loss_ignores_the_masked_copies_at_visible_positions():
    patch_scores = [random_patch_scores(seed) for seed in range(4)]
    _, hidden = masked_copies(random_crops())
    loss = swav.patch_swav_loss(patch_scores, hidden, EPSILON, NUM_ITERATIONS, TEMPERATURE)
    changed = [scores.clone() for scores in patch_scores]
    for masked, hidden_positions in zip(changed[2:], hidden):
        masked[~hidden_positions] = random_patch_scores(9)[~hidden_positions]
    torch.testing.assert_close(swav.patch_swav_loss(changed, hidden, EPSILON, NUM_ITERATIONS, TEMPERATURE), loss)
    changed[2][hidden[0]] = random_patch_scores(9)[hidden[0]]
    assert swav.patch_swav_loss(changed, hidden, EPSILON, NUM_ITERATIONS, TEMPERATURE) != loss


def test_patch_loss_trains_the_trunk_the_patch_head_and_the_patch_prototypes():
    model = swav.SwAVModel(NUM_PROTOTYPES, num_patch_prototypes=NUM_PATCH_PROTOTYPES)
    crops = random_crops()
    masked, hidden = masked_copies(crops)
    _, _, patch_scores = model(crops + masked, len(masked), NUM_GLOBAL_CROPS)
    loss = swav.patch_swav_loss(patch_scores, hidden, EPSILON, NUM_ITERATIONS, TEMPERATURE)
    loss.backward()
    assert torch.isfinite(loss)
    trained = ["backbone.conv", "patch_projector", "patch_prototypes"]
    untouched = ["backbone.fc", "projector.", "prototypes."]
    for name, parameter in model.named_parameters():
        if any(name.startswith(prefix) for prefix in trained):
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
        elif any(name.startswith(prefix) for prefix in untouched):
            assert parameter.grad is None, name


def test_default_backbone_is_the_resnet9():
    model = swav.SwAVModel(NUM_PROTOTYPES)
    assert type(model.backbone).__name__ == "Resnet9"
    assert model.backbone(torch.randn(2, 3, 96, 96)).shape == (2, swav.EMBEDDING_DIM)


def test_flip_average_is_the_mean_over_the_image_and_its_mirror_image():
    encoder = swav.SwAVModel(NUM_PROTOTYPES).backbone.eval()
    images = torch.randn(3, 3, 96, 96, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        averaged = swav.FlipAverage(encoder)(images)
        expected = (encoder(images) + encoder(images.flip(3))) / 2
        torch.testing.assert_close(averaged, expected)
        torch.testing.assert_close(swav.FlipAverage(encoder)(images.flip(3)), averaged, rtol=1e-4, atol=1e-5)


def test_flip_average_exports_the_same_embeddings(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    encoder = swav.FlipAverage(swav.SwAVModel(NUM_PROTOTYPES).backbone).eval()
    onnx_path = export_onnx(encoder, str(tmp_path / "model.onnx"))
    images = torch.randn(2, 3, 96, 96, generator=torch.Generator().manual_seed(1))
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    exported = session.run(None, {session.get_inputs()[0].name: images.numpy()})[0]
    with torch.no_grad():
        torch.testing.assert_close(torch.from_numpy(exported)[:, :swav.EMBEDDING_DIM], encoder(images),
                                   rtol=1e-4, atol=1e-4)
    assert os.path.getsize(onnx_path) < SUBMISSION_SIZE_CAP_BYTES


def test_zoom_average_is_the_mean_over_six_enlarged_centre_crops_and_mirror_images():
    encoder = swav.SwAVModel(NUM_PROTOTYPES).backbone.eval()
    images = torch.randn(3, 3, 96, 96, generator=torch.Generator().manual_seed(0))
    views = [images]
    for size in (80, 64):
        start = (96 - size) // 2
        crop = images[:, :, start:start + size, start:start + size]
        views.append(F.interpolate(crop, size=(96, 96), mode="bilinear", align_corners=False))
    with torch.no_grad():
        averaged = swav.ZoomFlipAverage(encoder)(images)
        expected = torch.stack([encoder(view) for view in views] + [encoder(view.flip(3)) for view in views]).mean(0)
        torch.testing.assert_close(averaged, expected, rtol=1e-4, atol=1e-5)
        # Every crop is centred, so mirroring the image only mirrors each view: the set of views stays the same.
        torch.testing.assert_close(swav.ZoomFlipAverage(encoder)(images.flip(3)), averaged, rtol=1e-4, atol=1e-5)


def test_zoom_average_with_only_the_full_image_is_the_flip_average():
    encoder = swav.SwAVModel(NUM_PROTOTYPES).backbone.eval()
    images = torch.randn(2, 3, 96, 96, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.testing.assert_close(swav.ZoomFlipAverage(encoder, crop_sizes=(96,))(images),
                                   swav.FlipAverage(encoder)(images))


@pytest.mark.parametrize("backbone", swav.BACKBONES)
def test_zoom_average_exports_the_same_embeddings(backbone, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    encoder = swav.ZoomFlipAverage(swav.SwAVModel(NUM_PROTOTYPES, backbone).backbone).eval()
    onnx_path = export_onnx(encoder, str(tmp_path / "model.onnx"))
    images = torch.randn(3, 3, 96, 96, generator=torch.Generator().manual_seed(1))
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    exported = session.run(None, {session.get_inputs()[0].name: images.numpy()})[0]
    with torch.no_grad():
        expected = encoder(images)
    torch.testing.assert_close(torch.from_numpy(exported)[:, :expected.shape[1]], expected, rtol=1e-4, atol=1e-4)
    assert os.path.getsize(onnx_path) < SUBMISSION_SIZE_CAP_BYTES


@pytest.mark.parametrize("backbone", swav.BACKBONES)
def test_backbone_fits_the_submission_format(backbone, tmp_path):
    encoder = swav.SwAVModel(NUM_PROTOTYPES, backbone).backbone.eval()
    float32_size_bytes = 4 * sum(parameter.numel() for parameter in encoder.parameters())
    assert float32_size_bytes < SUBMISSION_SIZE_CAP_BYTES
    assert encoder(torch.randn(2, 3, 96, 96)).shape[1] <= swav.EMBEDDING_DIM
    onnx_path = export_onnx(encoder, str(tmp_path / "model.onnx"))  # pads to EMBEDDING_DIM and checks the file
    assert os.path.getsize(onnx_path) < SUBMISSION_SIZE_CAP_BYTES


def test_narrow_resnet18_has_the_documented_size_and_output():
    backbone, output_dim = swav.make_backbone("resnet18-narrow")
    assert sum(parameter.numel() for parameter in backbone.parameters()) == 4_365_480
    assert output_dim == swav.NARROW_RESNET18_WIDTHS[-1]
    assert backbone.eval()(torch.randn(2, 3, 96, 96)).shape == (2, output_dim)


@pytest.mark.parametrize("backbone", ["resnet9", "resnet18-narrow"])
def test_backbone_batchnorm_follows_the_last_pass(backbone):
    # embed_crops relies on this: the exported running statistics must come from the 96-pixel pass.
    encoder, _ = swav.make_backbone(backbone)
    batchnorms = [module for module in encoder.modules() if isinstance(module, torch.nn.BatchNorm2d)]
    assert batchnorms and all(module.momentum == swav.BATCHNORM_MOMENTUM for module in batchnorms)


def test_mp_resnet9_is_the_resnet9_with_magnitude_preserving_layers_instead_of_batchnorm():
    mp, _ = swav.make_backbone("resnet9-mp")
    plain, _ = swav.make_backbone("resnet9")
    assert not any(isinstance(module, torch.nn.BatchNorm2d) for module in mp.modules())
    assert not any(isinstance(module, torch.nn.Conv2d) for module in mp.modules())
    # Every convolution keeps its shape; only the BatchNorm scales and shifts are gone.
    conv_shapes = [tuple(m.weight.shape) for m in plain.modules() if isinstance(m, torch.nn.Conv2d)]
    assert [tuple(m.weight.shape) for m in mp.modules() if isinstance(m, swav.MPConv2d)] == conv_shapes
    assert mp.fc.weight.shape == plain.fc.weight.shape


def test_mp_conv_filters_are_zero_centred_unit_vectors_whatever_is_stored():
    conv = swav.MPConv2d(4, 6)
    with torch.no_grad():
        conv.weight.mul_(5).add_(2)
    images = torch.randn(2, 4, 8, 8)
    filters = conv.normalized_weight().flatten(1)
    torch.testing.assert_close(filters.mean(dim=1), torch.zeros(6), atol=1e-6, rtol=0)
    torch.testing.assert_close(filters.norm(dim=1), torch.ones(6))
    before = conv(images)
    conv.normalize_()
    torch.testing.assert_close(conv.weight.flatten(1).norm(dim=1), torch.ones(6))
    torch.testing.assert_close(conv(images), before)


def test_mp_layers_keep_the_magnitude_of_white_noise():
    torch.manual_seed(0)
    noise = torch.randn(64, 128, 12, 12)
    with torch.no_grad():
        # Away from the border, where zero padding lowers the magnitude.
        assert swav.MPConv2d(128, 128)(noise)[:, :, 1:-1, 1:-1].pow(2).mean().item() == pytest.approx(1, abs=0.05)
        assert swav.mp_leaky_relu(noise).pow(2).mean().item() == pytest.approx(1, abs=0.05)
        block = swav.MPResidualBlock(128)
        assert block(noise).pow(2).mean().item() == pytest.approx(1, abs=0.2)


def test_mp_embedding_does_not_depend_on_the_batch_or_the_mode():
    encoder = swav.MPResnet9()
    images = torch.randn(4, 3, 96, 96, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        together = encoder.train()(images)
        torch.testing.assert_close(encoder(images[:1]), together[:1], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(encoder.eval()(images), together)


def test_normalize_weights_rescales_the_mp_filters_and_the_prototypes():
    model = swav.SwAVModel(NUM_PROTOTYPES, "resnet9-mp")
    convs = [module for module in model.backbone.modules() if isinstance(module, swav.MPConv2d)]
    with torch.no_grad():
        for conv in convs:
            conv.weight.mul_(3)
        model.prototypes.weight.mul_(3)
    model.normalize_weights()
    for conv in convs:
        torch.testing.assert_close(conv.weight.flatten(1).norm(dim=1), torch.ones(conv.weight.shape[0]))
    torch.testing.assert_close(model.prototypes.weight.norm(dim=1), torch.ones(NUM_PROTOTYPES))


def test_same_seed_gives_the_same_starting_weights():
    def starting_weights(seed):
        torch.manual_seed(seed)
        return swav.make_backbone("resnet18-narrow")[0].state_dict()

    first, again, other = starting_weights(0), starting_weights(0), starting_weights(1)
    assert all(torch.equal(first[name], again[name]) for name in first)
    assert not all(torch.equal(first[name], other[name]) for name in first)


def test_unknown_backbone_is_rejected():
    with pytest.raises(ValueError, match="unknown backbone"):
        swav.make_backbone("resnet50")


def test_loss_takes_targets_from_global_crops_only(monkeypatch):
    crop_scores = [random_scores(seed) for seed in range(NUM_GLOBAL_CROPS + NUM_LOCAL_CROPS)]
    target_sources = []
    real_sinkhorn = swav.sinkhorn

    def recording_sinkhorn(scores, epsilon, num_iterations):
        target_sources.append(next(index for index, candidate in enumerate(crop_scores) if candidate is scores))
        return real_sinkhorn(scores, epsilon, num_iterations)

    monkeypatch.setattr(swav, "sinkhorn", recording_sinkhorn)
    swav.swav_loss(crop_scores, NUM_GLOBAL_CROPS, EPSILON, NUM_ITERATIONS, TEMPERATURE)
    assert target_sources == [0, 1]


def test_loss_is_the_mean_over_all_ten_target_predictor_pairs():
    crop_scores = [random_scores(seed) for seed in range(NUM_GLOBAL_CROPS + NUM_LOCAL_CROPS)]
    target_predictor_pairs = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 0), (1, 2), (1, 3), (1, 4), (1, 5)]

    def cross_entropy(target_index, predictor_index):
        targets = swav.sinkhorn(crop_scores[target_index], EPSILON, NUM_ITERATIONS)
        log_predictions = F.log_softmax(crop_scores[predictor_index] / TEMPERATURE, dim=1)
        return -(targets * log_predictions).sum(dim=1).mean()

    expected = torch.stack([cross_entropy(*pair) for pair in target_predictor_pairs]).mean()
    loss = swav.swav_loss(crop_scores, NUM_GLOBAL_CROPS, EPSILON, NUM_ITERATIONS, TEMPERATURE)
    torch.testing.assert_close(loss, expected)


def test_loss_trains_backbone_projector_and_prototypes():
    model = swav.SwAVModel(NUM_PROTOTYPES)
    _, crop_scores = model(random_crops())
    loss = swav.swav_loss(crop_scores, NUM_GLOBAL_CROPS, EPSILON, NUM_ITERATIONS, TEMPERATURE)
    loss.backward()
    assert torch.isfinite(loss)
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name


@pytest.mark.parametrize("length", [0, 12])
def test_queue_length_must_be_a_positive_multiple_of_the_batch_size(length):
    with pytest.raises(ValueError):
        swav.FeatureQueue(length, batch_size=8, num_global_crops=NUM_GLOBAL_CROPS, device="cpu")


def test_queue_keeps_the_newest_global_crops_first_and_drops_the_oldest():
    queue = swav.FeatureQueue(length=2 * BATCH_SIZE, batch_size=BATCH_SIZE,
                              num_global_crops=NUM_GLOBAL_CROPS, device="cpu")
    batches = [random_projections(seed) for seed in range(3)]
    queue.push(batches[0])
    assert not queue.is_full
    queue.push(batches[1])
    assert queue.is_full
    queue.push(batches[2])
    assert queue.is_full
    for crop_index in range(NUM_GLOBAL_CROPS):
        expected = torch.cat([batches[2][crop_index], batches[1][crop_index]])
        torch.testing.assert_close(queue.projections[crop_index], expected, rtol=0, atol=0)


def test_queue_stores_no_gradient_history():
    queue = swav.FeatureQueue(BATCH_SIZE, BATCH_SIZE, NUM_GLOBAL_CROPS, device="cpu")
    queue.push([projections.requires_grad_() for projections in random_projections(0)])
    prototypes = torch.nn.Linear(swav.PROJECTION_DIM, NUM_PROTOTYPES, bias=False)
    assert not queue.projections.requires_grad
    assert not any(scores.requires_grad for scores in queue.scores(prototypes))


def test_loss_with_queue_takes_targets_from_the_batch_rows_of_a_joint_sinkhorn():
    crop_scores = [random_scores(seed) for seed in range(NUM_GLOBAL_CROPS + NUM_LOCAL_CROPS)]
    queue_scores = [random_scores(100 + seed, batch_size=3 * BATCH_SIZE) for seed in range(NUM_GLOBAL_CROPS)]

    def cross_entropy(target_index, predictor_index):
        joint_scores = torch.cat([queue_scores[target_index], crop_scores[target_index]])
        targets = swav.sinkhorn(joint_scores, EPSILON, NUM_ITERATIONS)[-BATCH_SIZE:]
        log_predictions = F.log_softmax(crop_scores[predictor_index] / TEMPERATURE, dim=1)
        return -(targets * log_predictions).sum(dim=1).mean()

    pairs = [(target, predictor) for target in range(NUM_GLOBAL_CROPS)
             for predictor in range(NUM_GLOBAL_CROPS + NUM_LOCAL_CROPS) if predictor != target]
    expected = torch.stack([cross_entropy(*pair) for pair in pairs]).mean()
    loss = swav.swav_loss(crop_scores, NUM_GLOBAL_CROPS, EPSILON, NUM_ITERATIONS, TEMPERATURE, queue_scores)
    torch.testing.assert_close(loss, expected)
    loss_without_queue = swav.swav_loss(crop_scores, NUM_GLOBAL_CROPS, EPSILON, NUM_ITERATIONS, TEMPERATURE)
    assert not torch.isclose(loss, loss_without_queue)
