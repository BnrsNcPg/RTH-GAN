import pytest
import torch

from models.modules.manuscript_hierarchy import (
    HyperbolicHierarchicalRelationModeling,
    MaskGuidedRegionEmbedding,
    NodeToSpatialProjection,
    PoincareBall,
)


@pytest.mark.parametrize("shape,num_bg_nodes", [((2, 4, 5, 7), 4), ((1, 4, 1, 1), 5)])
def test_region_pooling_is_normalized_with_shared_pixel_boundaries(shape, num_bg_nodes):
    batch, channels, height, width = shape
    features = torch.arange(batch * channels * height * width, dtype=torch.float32).reshape(shape)
    fg_masks = torch.linspace(-1, 1, 2 * height * width).reshape(1, 2, height, width).expand(batch, -1, -1, -1)
    bg_mask = torch.zeros(batch, 1, height, width)
    attention = torch.tensor([0.4, 0.6]).view(1, 2, 1, 1).expand_as(fg_masks)
    module = MaskGuidedRegionEmbedding(channels, 3, 2, num_bg_nodes)
    nodes, spatial, details = module(features, fg_masks, bg_mask, attention, return_details=True)
    pooling = details["node_pooling_weights"]
    mass = details["node_pooling_mass"]
    assert nodes.shape == (batch, 2 + num_bg_nodes, 3)
    assert spatial.shape == (batch, 2 + num_bg_nodes, height, width)
    torch.testing.assert_close(pooling[:, :2], attention * (4 * fg_masks).sigmoid())
    torch.testing.assert_close(pooling[:, 2:].sum(1), torch.full((batch, height, width), 0.5))
    assert (pooling >= 0).all() and (mass > 0).all() and (spatial >= 0).all()
    torch.testing.assert_close(spatial.sum(1), torch.ones(batch, height, width))
    torch.testing.assert_close(spatial, pooling / pooling.sum(1, keepdim=True))
    pooled = torch.einsum("bkhw,bchw->bkc", pooling, features) / (mass + 1e-6)
    expected = torch.cat([module.foreground_projection(pooled[:, :2]), module.background_projection(pooled[:, 2:])], dim=1)
    torch.testing.assert_close(nodes, expected + module.node_identity)


def test_region_pooling_handles_zero_attention_and_underflowed_mask_confidence():
    features = torch.ones(1, 4, 3, 3, requires_grad=True)
    fg_masks = torch.full((1, 2, 3, 3), -1.0, requires_grad=True)
    bg_mask = torch.full((1, 1, 3, 3), -1.0, requires_grad=True)
    attention = torch.zeros_like(fg_masks, requires_grad=True)
    module = MaskGuidedRegionEmbedding(4, 3, 2, 4, temperature=128)
    nodes, spatial, details = module(features, fg_masks, bg_mask, attention, return_details=True)
    torch.testing.assert_close(details["node_pooling_mass"], torch.zeros(1, 6, 1))
    torch.testing.assert_close(nodes[0], module.node_identity)
    assert torch.count_nonzero(spatial[:, :2]) == 0
    torch.testing.assert_close(spatial.sum(1), torch.ones(1, 3, 3))
    (nodes.square().sum() + spatial.square().sum()).backward()
    assert all(torch.isfinite(tensor.grad).all() for tensor in (features, fg_masks, bg_mask, attention))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("curvature", [0.1, 1.0, 9.0])
def test_poincare_maps_and_geodesics(curvature, dtype):
    ball = PoincareBall(curvature)
    value = torch.tensor([[[0.0, 0.0], [0.2, -0.1], [-0.2, -0.25]]], dtype=dtype, requires_grad=True)
    points = ball.exp(value)
    assert (curvature * points.square().sum(-1) < 1).all()
    restored = ball.log(points)
    torch.testing.assert_close(restored, value)
    restored.sum().backward()
    torch.testing.assert_close(value.grad, torch.ones_like(value))

    left, right = points[:, 1:2], points[:, 2:]
    torch.testing.assert_close(ball.interpolate(left, right, 0), left)
    torch.testing.assert_close(ball.interpolate(left, right, 1), right)
    middle = ball.interpolate(left, right, 0.35)
    torch.testing.assert_close(ball.distance(left, middle), 0.35 * ball.distance(left, right))
    torch.testing.assert_close(ball.distance(torch.zeros_like(left), left), 2 * value[:, 1:2].norm(dim=-1, keepdim=True))


def test_hhrm_has_intrinsic_means_and_cross_group_gradients():
    torch.manual_seed(27)
    module = HyperbolicHierarchicalRelationModeling(3, 3, 2, frechet_iterations=8).double()
    nodes = (0.55 * torch.randn(2, 5, 3, dtype=torch.float64)).requires_grad_()
    updated, details = module(nodes, return_details=True)
    keys = ("foreground_group", "background_group", "scene_root")
    assert all(details[key].shape == (2, 1, 3) for key in keys)
    assert (details["scene_root"].norm(dim=-1) > 0).all()
    for key in (*keys, "hyperbolic_nodes", "updated_hyperbolic_nodes"):
        assert (details[key].norm(dim=-1) < 1).all()
    assert (details["frechet_residuals"] <= details["frechet_initial_residuals"] + 1e-10).all()
    assert details["frechet_residuals"].max() < 1e-3
    assert torch.linalg.matrix_rank(updated).min() == 3

    changed = nodes.detach().clone()
    changed[:, -1, 0] += 0.6
    assert not torch.allclose(module(changed)[:, 0], updated[:, 0])
    assert not torch.allclose(details["updated_hyperbolic_nodes"], details["hyperbolic_nodes"])
    updated[:, 0].square().sum().backward()
    assert nodes.grad[:, -1].abs().sum() > 0
    assert all(torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0 for parameter in module.parameters())


def test_hhrm_bounds_zero_and_high_norm_nodes_before_relation_updates():
    torch.manual_seed(19)
    curvature, bound = 9.0, 1.0
    module = HyperbolicHierarchicalRelationModeling(4, 2, 2, curvature=curvature, tangent_bound=bound)
    first = torch.zeros(1, 4, 4)
    second = 1e6 * torch.randn_like(first)
    nodes = torch.cat([first, second]).requires_grad_()
    updated, details = module(nodes, return_details=True)
    radius = curvature**0.5 * details["hyperbolic_nodes"].norm(dim=-1)
    assert radius.max() <= torch.tanh(torch.tensor(1.25 * bound))
    assert torch.isfinite(updated).all()
    assert details["frechet_residuals"].max() < details["frechet_initial_residuals"].max()
    updated.square().sum().backward()
    assert torch.isfinite(nodes.grad).all()


def test_no_hierarchy_is_nodewise_and_retains_mobius_geometry():
    torch.manual_seed(31)
    nodes = torch.randn(1, 5, 3, dtype=torch.float64)
    ball_control = HyperbolicHierarchicalRelationModeling(3, 3, 2, hierarchy_enabled=False).double()
    flat_control = HyperbolicHierarchicalRelationModeling(3, 3, 2, geometry="euclidean", hierarchy_enabled=False).double()
    flat_control.load_state_dict(ball_control.state_dict())
    updated, details = ball_control(nodes, return_details=True)
    assert "scene_root" not in details
    assert not torch.allclose(updated, flat_control(nodes))
    changed = nodes.clone()
    changed[:, -1] += 1
    torch.testing.assert_close(ball_control(changed)[:, :-1], updated[:, :-1])


def test_node_to_spatial_projection_keeps_regional_differences():
    projector = NodeToSpatialProjection(2, 2)
    with torch.no_grad():
        projector.output_projection.weight.copy_(torch.eye(2).view(2, 2, 1, 1))
        projector.output_projection.bias.zero_()
    nodes = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], requires_grad=True)
    beta = torch.tensor([[[[1.0, 0.0, 0.25]], [[0.0, 1.0, 0.75]]]], requires_grad=True)
    spatial = projector(nodes, beta)
    assert spatial.shape == (1, 2, 1, 3)
    torch.testing.assert_close(spatial, torch.tensor([[[[1.0, 3.0, 2.5]], [[2.0, 4.0, 3.5]]]]))
    spatial.square().mean().backward()
    assert all(torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0 for tensor in (nodes, beta))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))])
def test_mask_to_spatial_relation_path_has_finite_gradients_with_autocast(device):
    torch.manual_seed(116)
    region = MaskGuidedRegionEmbedding(4, 6, 3, 4).to(device)
    relation = HyperbolicHierarchicalRelationModeling(6, 3, 4).to(device)
    projector = NodeToSpatialProjection(6, 4).to(device)
    features = torch.randn(1, 4, 5, 7, device=device, requires_grad=True)
    mask_logits = torch.randn(1, 4, 5, 7, device=device, requires_grad=True)
    semantic_logits = torch.randn(1, 3, 5, 7, device=device, requires_grad=True)
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    with torch.autocast(device, dtype=dtype):
        masks = mask_logits.tanh()
        nodes, spatial = region(features, masks[:, :-1], masks[:, -1:], semantic_logits.softmax(dim=1))
        output = projector(relation(nodes), spatial)
    assert output.dtype == dtype and torch.isfinite(output).all()
    assert not torch.allclose(output[..., 0, 0], output[..., -1, -1])
    output.float().square().mean().backward()
    for tensor in (features, mask_logits, semantic_logits, *region.parameters(), *relation.parameters(), *projector.parameters()):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
