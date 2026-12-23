import pytest
import torch
from torch.nn import functional as F

from models.manuscript_ablation import build_manuscript_generator
from models.modules.manuscript_fusion import HierarchicalFeatureFusion
from models.rghsg import ARCHITECTURE_MODES


SETTINGS = {
    "widths": (4, 8, 16, 32), "depths": (1, 1, 1, 1), "feature_channels": 8,
    "attention_heads": 2, "masks": 3,
    "pinn": {"hidden_channels": 8, "hidden_layers": 1, "positional_frequencies": 1},
}


@pytest.fixture(autouse=True)
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def generator(**settings):
    return build_manuscript_generator({"generator": {**SETTINGS, **settings}})


@pytest.mark.parametrize("gate_enabled", [True, False])
def test_taff_fusion_formula_on_odd_spatial_dimensions(gate_enabled):
    module = HierarchicalFeatureFusion(4, gate_enabled=gate_enabled)
    foreground, background, hierarchical = [torch.randn(2, 4, 3, 5, requires_grad=True) for _ in range(3)]
    fused, details = module(foreground, background, hierarchical, return_details=True)
    local = module.euclidean(torch.cat([foreground, background], dim=1))
    gamma = details["fusion_gate"]
    torch.testing.assert_close(details["F_loc"], local)
    torch.testing.assert_close(details["F_hyp"], hierarchical)
    if gate_enabled:
        assert gamma.shape == local.shape == hierarchical.shape
        assert torch.isfinite(gamma).all() and ((gamma >= 0) & (gamma <= 1)).all()
        torch.testing.assert_close(gamma, module.gate(torch.cat([local, hierarchical], dim=1)).sigmoid())
        torch.testing.assert_close(fused, gamma * local + (1 - gamma) * hierarchical)
    else:
        assert gamma is None and module.gate is None
        torch.testing.assert_close(fused, (local + hierarchical) * 0.5)
    fused.square().mean().backward()
    for tensor in (foreground, background, hierarchical):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ARCHITECTURE_MODES)
def test_rgg_architecture_modes_keep_shape_frozen_priors_and_finite_backward(mode):
    torch.manual_seed(17)
    model = generator(architecture_mode=mode)
    shape = (2, 3, 32, 64) if mode == "hyperbolic_hierarchy" else (1, 3, 32, 32)
    visible = torch.rand(*shape)
    output, details = model(visible, return_details=True)
    assert torch.isfinite(output).all() and (output.abs() <= 1).all()
    assert output.shape == (shape[0], 1, *shape[-2:])
    assert model.architecture_metadata()["architecture_mode"] == mode
    assert not model.retinex.training
    output.square().mean().backward()
    assert all(not p.requires_grad and p.grad is None for p in model.retinex.parameters())
    branches = [model.mask_head, model.semantic_logits, model.decoder]
    if hasattr(model, "fusion"):
        branches.append(model.fusion)
    for branch in branches:
        gradients = [p.grad for p in branch.parameters()]
        assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
        assert any(gradient.abs().sum() > 0 for gradient in gradients)
    if mode == "legacy_radial":
        assert "alpha" in details and "F_hyp" not in details
    else:
        spatial_shape = (shape[0], 8, shape[-2] // 2, shape[-1] // 2)
        fields = ("F_fg", "F_bg", "F_fuse", "F_loc" if mode == "local_branch_only" else "F_hyp")
        for name in fields:
            assert details[name].shape == spatial_shape
            assert torch.isfinite(details[name]).all()
        if mode == "local_branch_only":
            assert "node_embeddings" not in details and details["F_fuse"] is details["F_loc"]
        else:
            assert details["node_embeddings"].shape == (shape[0], 7, 8)
        if mode == "hyperbolic_hierarchy_only":
            assert "F_loc" not in details and "fusion_gate" not in details
        elif mode != "local_branch_only":
            assert details["F_loc"].shape == spatial_shape and torch.isfinite(details["F_loc"]).all()
            assert (details["fusion_gate"] is None) == (mode == "hyperbolic_hierarchy_no_gate")
        assert "alpha" not in details
        with torch.no_grad():
            torch.testing.assert_close(model(visible), output)


@pytest.mark.parametrize("variant", ["without_ig_sagn", "plain_mask_head", "without_hhrm", "local_only"])
def test_new_paper_controls_use_the_declared_features(tmp_path, variant):
    from scripts.run_manuscript_ablation import build_config

    dataset = tmp_path / "dataset.yaml"
    dataset.write_text("dataset:\n  name: synthetic\n  input_mode: jpeg_intensity\n  manifest: unused.csv\n")
    config = build_config(dataset, variant, smoke=True)
    model = build_manuscript_generator(config["model"])
    decoder_inputs, mask_logits = [], []
    with model.decoder.register_forward_pre_hook(lambda _, args: decoder_inputs.append(args[0])), \
            model.mask_head.register_forward_hook(lambda _, __, output: mask_logits.append(output)):
        generated, details = model(torch.rand(1, 3, 32, 32), return_details=True)
    assert generated.shape == (1, 1, 32, 32)
    if variant == "without_ig_sagn":
        assert not hasattr(model, "illumination_encoder") and not hasattr(model, "semantic_logits")
        torch.testing.assert_close(details["attention"], torch.full_like(details["attention"], 1 / 3))
        assert "scene_root" in details and details["fusion_gate"] is not None
    elif variant == "plain_mask_head":
        assert not hasattr(model, "mask_decoder")
        assert model.mask_head.kernel_size == (1, 1)
        expected = F.interpolate(mask_logits[0], scale_factor=2, mode="bilinear", align_corners=False).tanh()
        torch.testing.assert_close(details["masks"], expected)
        assert "scene_root" in details and details["fusion_gate"] is not None
    elif variant == "without_hhrm":
        assert not hasattr(model, "relation_model") and "scene_root" not in details
        assert details["updated_node_embeddings"] is details["node_embeddings"]
        expected = model.node_to_spatial(details["node_embeddings"], details["spatial_weights"])
        torch.testing.assert_close(details["F_hyp"], expected)
        assert details["fusion_gate"] is not None
    else:
        assert not hasattr(model, "region_embedding") and model.fusion.gate is None
        assert decoder_inputs[0] is details["F_loc"]

    generated.square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters() if parameter.requires_grad)
    full = build_manuscript_generator(build_config(dataset, "full", smoke=True)["model"])
    with pytest.raises(RuntimeError, match="Checkpoint architecture is incompatible"):
        model.load_state_dict(full.state_dict(), strict=False)


@pytest.mark.parametrize("mode", ["hyperbolic_hierarchy", "hyperbolic_hierarchy_late"])
def test_region_source_and_mask_gradients_through_spatial_projection(mode):
    torch.manual_seed(31)
    model = generator(architecture_mode=mode, hyperbolic_embedding_dim=6, num_bg_nodes=5)
    projected, pooled = [], []
    with model.visible_projection.register_forward_hook(lambda _, __, result: projected.append(result)), \
            model.region_embedding.register_forward_pre_hook(lambda _, args: pooled.append(args[0])):
        _, details = model(torch.rand(1, 3, 32, 32), return_details=True)
    feature = F.interpolate(projected[0], size=(16, 16), mode="bilinear", align_corners=False)
    masks, attention = details["masks"], details["attention"]
    torch.testing.assert_close(details["F_fg"], feature * (masks[:, :-1] * attention).sum(1, keepdim=True))
    torch.testing.assert_close(details["F_bg"], feature * masks[:, -1:])
    expected_source = details["F_loc"] if mode == "hyperbolic_hierarchy_late" else feature
    torch.testing.assert_close(pooled[0], expected_source, atol=0, rtol=0)
    weights = details["spatial_weights"]
    assert weights.shape == (1, 8, 16, 16) and (weights >= 0).all()
    torch.testing.assert_close(weights.sum(1), torch.ones(1, 16, 16))
    assert details["node_embeddings"].shape == (1, 8, 6)
    details["F_hyp"].square().mean().backward()
    for branch in (model.region_embedding, model.relation_model, model.node_to_spatial,
                   model.mask_head, model.semantic_logits, model.visible_projection):
        gradients = [p.grad for p in branch.parameters() if p.grad is not None]
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert any(gradient.abs().sum() > 0 for gradient in gradients)


def test_legacy_weights_load_strictly_and_new_modes_reject_incompatible_architecture():
    implicit, legacy = generator().eval(), generator(architecture_mode="legacy_radial").eval()
    checkpoint = implicit.state_dict()
    assert checkpoint.keys() == legacy.state_dict().keys()
    assert "fusion.interpolation.0.weight" in checkpoint
    assert "_hierarchy_state_code" not in checkpoint
    legacy.load_state_dict(checkpoint, strict=True)
    visible = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(implicit(visible), legacy(visible), atol=0, rtol=0)

    hierarchy = generator(architecture_mode="hyperbolic_hierarchy").eval()
    euclidean = generator(architecture_mode="euclidean_hierarchy").eval()
    assert sum(p.numel() for p in hierarchy.parameters()) == sum(p.numel() for p in euclidean.parameters())
    with pytest.raises(RuntimeError, match="Checkpoint architecture is incompatible"):
        hierarchy.load_state_dict(checkpoint, strict=False)
    with pytest.raises(RuntimeError, match="Checkpoint architecture is incompatible"):
        legacy.load_state_dict(hierarchy.state_dict(), strict=False)
    with pytest.raises(RuntimeError, match="Checkpoint architecture is incompatible"):
        euclidean.load_state_dict(hierarchy.state_dict())
    restored = generator(architecture_mode="hyperbolic_hierarchy").eval()
    restored.load_state_dict(hierarchy.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(restored(visible), hierarchy(visible), atol=0, rtol=0)


def test_hhrm_only_passes_the_spatial_readout_directly_to_the_decoder():
    torch.manual_seed(31)
    model = generator(architecture_mode="hyperbolic_hierarchy_only")
    assert not hasattr(model, "fusion")
    assert model.architecture_metadata()["decoder_feature_source"] == "F_hyp"
    assert not model.architecture_metadata()["hierarchical_gate_enabled"]
    readouts, decoder_inputs = [], []
    with model.node_to_spatial.register_forward_hook(lambda _, __, result: readouts.append(result)), \
            model.decoder.register_forward_pre_hook(lambda _, args: decoder_inputs.append(args[0])):
        visible = torch.rand(1, 3, 32, 32)
        output, details = model(visible, return_details=True)
        with torch.no_grad():
            torch.testing.assert_close(model(visible), output)
    assert readouts[0] is decoder_inputs[0] is details["F_hyp"] is details["F_fuse"]
    assert readouts[1] is decoder_inputs[1]

    output.square().mean().backward()
    for branch in (model.region_embedding, model.relation_model, model.node_to_spatial):
        gradients = [parameter.grad for parameter in branch.parameters()]
        assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
        assert any(gradient.abs().sum() > 0 for gradient in gradients)

    fixed_fusion = generator(architecture_mode="hyperbolic_hierarchy_no_gate")
    with pytest.raises(RuntimeError, match="Checkpoint architecture is incompatible"):
        model.load_state_dict(fixed_fusion.state_dict(), strict=False)
    with pytest.raises(RuntimeError, match="Checkpoint architecture is incompatible"):
        fixed_fusion.load_state_dict(model.state_dict(), strict=False)
    with pytest.raises(ValueError, match="hyperbolic_hierarchy_only requires hierarchical_gate_enabled=false"):
        generator(architecture_mode="hyperbolic_hierarchy_only", hierarchical_gate_enabled=True)


def test_hierarchy_configuration_resolves_nodes_and_gate():
    model = generator(masks=None, num_fg_nodes=2, num_bg_nodes=5, hyperbolic_embedding_dim=4,
                      architecture_mode="hyperbolic_hierarchy", hierarchical_gate_enabled=False,
                      hyperbolic_curvature=0.25, frechet_iterations=3, node_pool_temperature=2.0)
    settings = model.architecture_metadata()
    assert settings["architecture_mode"] == "hyperbolic_hierarchy_no_gate"
    assert settings["num_fg_nodes"] == model.semantic_logits.out_channels == 2
    assert settings["num_region_nodes"] == 7 and settings["num_hyperbolic_nodes"] == 10
    assert settings["hyperbolic_embedding_dim"] == 4 and settings["hierarchy_depth"] == 3
    assert settings["hyperbolic_curvature"] == .25 and settings["frechet_iterations"] == 3
    assert settings["node_pool_temperature"] == 2.0 and not settings["hierarchical_gate_enabled"]
    with pytest.raises(ValueError, match="num_fg_nodes must match masks"):
        generator(num_fg_nodes=2)
    with pytest.raises(ValueError, match="hierarchy_depth must be 3"):
        generator(hierarchy_depth=4)


def test_unet_baseline_rejects_hierarchy_configuration():
    with pytest.raises(ValueError, match="require the RGG generator"):
        build_manuscript_generator({"variant": "n", "generator": {"architecture_mode": "hyperbolic_hierarchy"}})
