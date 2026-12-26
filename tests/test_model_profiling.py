import pytest
import torch
from torch import nn
from torchvision.ops import DeformConv2d

from experiment_utils import read_yaml
from scripts.benchmark_inference import benchmark_inference
from scripts.model_profiling import build_profile_generator, contraction_counts, inference_scope, parameter_counts, profile_identity


def test_core_counts_match_analytic_linear_and_grouped_convolution_costs():
    model = nn.Sequential(nn.Conv2d(4, 6, 3, groups=2), nn.Flatten(), nn.Linear(6 * 3 * 3, 5))
    report = contraction_counts(model, torch.rand(2, 4, 5, 5))
    assert report["macs"] == 2 * 6 * 3 * 3 * 2 * 3 * 3 + 2 * 5 * 54
    assert report["flops"] == 2 * report["macs"]
    assert report["flops_complete"] is False
    assert not list(model[0]._forward_hooks)


def test_transposed_convolution_uses_declared_input_site_convention():
    model = nn.ConvTranspose2d(3, 2, 4, stride=2, padding=1)
    report = contraction_counts(model, torch.zeros(1, 3, 4, 4))
    assert report["macs"] == 3 * 4 * 4 * 2 * 4 * 4


def test_deformable_weighted_sums_are_included():
    class Deform(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = DeformConv2d(2, 3, 3, padding=1)

        def forward(self, value):
            return self.conv(value, value.new_zeros(1, 18, 4, 4))
    report = contraction_counts(Deform(), torch.zeros(1, 2, 4, 4))
    assert report["macs_by_component"]["deformable_convolution"] == 3 * 4 * 4 * 2 * 3 * 3


def test_manuscript_default_counts_include_frozen_prior_and_reject_mismatched_method():
    method = read_yaml("configs/methods/rthgan_manuscript.yaml")
    config = read_yaml("configs/model/rthgan_manuscript.yaml")
    model = build_profile_generator(method, config, "cpu")
    counts = parameter_counts(model)
    assert counts["params"] == 15_767_750
    assert counts["pinn_params"] == 2_785
    assert counts["hierarchy_params"] == 0
    assert counts["trainable_params"] == counts["params"] - counts["pinn_params"]
    assert inference_scope(model)["includes_pinn_prior"]
    assert not inference_scope(model)["includes_pinn_pde_loss"]
    with pytest.raises(ValueError, match="architecture"):
        build_profile_generator(method, {"model": {"name": "unsupported"}}, "cpu")


def test_manuscript_attention_products_and_dense_prior_are_counted():
    method = read_yaml("configs/methods/rthgan_manuscript.yaml")
    config = {"model": {"name": "rthgan_manuscript", "generator": {
        "widths": [4, 8, 16, 32], "depths": [1, 1, 1, 1], "feature_channels": 8, "attention_heads": 2}}}
    model = build_profile_generator(method, config, "cpu")
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        counts = contraction_counts(model, torch.rand(1, 3, 32, 32))["macs_by_component"]
    finally:
        torch.set_num_threads(previous)
    assert counts["attention_products"] == 2 * (4 * 64**2 + 8 * 16**2 + 16 * 4**2)
    assert counts["pinn_linear"] == 32 * 32 * (19 * 32 + 2 * 32 * 32 + 32)
    assert counts["deformable_convolution"] > 0


def test_hierarchy_report_covers_region_contractions_and_effective_architecture():
    method = read_yaml("configs/methods/rthgan_manuscript.yaml")
    config = {"model": {"name": "rthgan_manuscript", "generator": {
        "widths": [4, 8, 16, 32], "depths": [1, 1, 1, 1], "feature_channels": 8, "attention_heads": 2,
        "architecture_mode": "hyperbolic_hierarchy", "hyperbolic_embedding_dim": 6,
        "num_bg_nodes": 3, "frechet_iterations": 2,
    }}}
    generator = build_profile_generator(method, config, "cpu")
    name, metadata = profile_identity(generator, method["method"])
    assert name == "rthgan_manuscript_hyperbolic_hierarchy"
    assert metadata["num_region_nodes"] == 7
    assert metadata["num_hyperbolic_nodes"] == 10
    assert metadata["frechet_iterations"] == 2
    assert parameter_counts(generator)["hierarchy_params"] > 0

    report = contraction_counts(generator, torch.rand(2, 3, 32, 32))
    assert report["macs_by_component"]["region_pooling_products"] == 2 * 7 * 16 * 16 * 8
    assert report["macs_by_component"]["node_to_spatial_products"] == 2 * 7 * 16 * 16 * 6
    assert report["flops_complete"] is False
    assert "Karcher iterations and geodesic updates" in report["excluded_operations"]


def test_cpu_benchmark_reports_latency_and_fps_with_no_gpu_memory_measurement():
    model = nn.Conv2d(3, 1, 1).eval()
    report = benchmark_inference(model, torch.rand(1, 3, 8, 8), warmup=1, iterations=2)
    assert report["warmup_iterations"] == 1
    assert report["measured_iterations"] == 2
    assert report["mean_latency_ms"] > 0
    assert report["fps"] == pytest.approx(1000.0 / report["mean_latency_ms"])
    assert report["peak_gpu_memory_mb"] is None


@pytest.mark.parametrize("saved_mode", [None, "hyperbolic_hierarchy"])
def test_checkpoint_builder_uses_saved_architecture_instead_of_cli_config(tmp_path, saved_mode):
    method = read_yaml("configs/methods/rthgan_manuscript.yaml")
    config = {"model": {"name": "rthgan_manuscript", "generator": {
        "widths": [4, 8, 16, 32], "depths": [1, 1, 1, 1], "feature_channels": 8, "attention_heads": 2}}}
    generator_config = config["model"]["generator"]
    if saved_mode is not None:
        generator_config["architecture_mode"] = saved_mode
    model_config = {"model": {**config["model"], "generator": {
        **generator_config, "architecture_mode": saved_mode or "legacy_radial",
    }}}
    model = build_profile_generator(method, model_config, "cpu")
    path = tmp_path / "checkpoint.pth"
    torch.save({"format": "rthgan_manuscript_v1", "config": config,
                "trainer": {"generator": model.state_dict()}}, path)
    restored = build_profile_generator(method, read_yaml("configs/model/rthgan_manuscript.yaml"), "cpu", path)
    assert restored.architecture_mode == (saved_mode or "legacy_radial")
    assert parameter_counts(restored) == parameter_counts(model)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value)

    torch.save({"format": "rthgan_manuscript_v1", "config": config,
                "architecture": {**model.architecture_metadata(), "num_bg_nodes": 7},
                "trainer": {"generator": model.state_dict()}}, path)
    with pytest.raises(ValueError, match="architecture metadata"):
        build_profile_generator(method, config, "cpu", path)


def test_checkpoint_builder_uses_saved_manuscript_unet_variant(tmp_path):
    method = read_yaml("configs/methods/rthgan_manuscript.yaml")
    config = {"model": {"name": "rthgan_manuscript", "variant": "n_pinn", "baseline_generator": {"base_channels": 2}}}
    model = build_profile_generator(method, config, "cpu")
    path = tmp_path / "checkpoint.pth"
    torch.save({"format": "rthgan_manuscript_v1", "config": config, "architecture": None,
                "trainer": {"generator": model.state_dict()}}, path)
    restored = build_profile_generator(method, read_yaml("configs/model/rthgan_manuscript.yaml"), "cpu", path)
    assert profile_identity(restored, method["method"]) == ("rthgan_manuscript_n_pinn", {"model_variant": "n_pinn"})
    assert parameter_counts(restored) == parameter_counts(model)
    assert inference_scope(restored)["includes_pinn_prior"]
