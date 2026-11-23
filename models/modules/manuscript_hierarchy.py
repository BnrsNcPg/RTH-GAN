"""Mask-guided region nodes and fixed three-level relation modeling."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _working_dtype(value):
    return torch.float64 if value.dtype == torch.float64 else torch.float32


def _interval_overlap(size, count, reference):
    # Fractional pixel overlap keeps every interval nonempty, including when
    # the number of intervals exceeds the corresponding spatial dimension.
    pixels = torch.arange(size, device=reference.device, dtype=reference.dtype)
    edges = torch.linspace(0, size, count + 1, device=reference.device, dtype=reference.dtype)
    return (torch.minimum(pixels + 1, edges[1:, None]) -
            torch.maximum(pixels, edges[:-1, None])).clamp_min(0)


def _background_partitions(height, width, count, reference):
    rows = math.isqrt(count)
    columns, extra = divmod(count, rows)
    vertical = _interval_overlap(height, rows, reference)
    return torch.cat([
        vertical[row, None, :, None] * _interval_overlap(width, columns + (row < extra), reference)[:, None, :]
        for row in range(rows)
    ])


def _log_positive(weight):
    # The mask keeps exact geometric zeros while the clamp keeps log backward
    # defined, even when a half-precision attention entry has underflowed.
    return weight.clamp_min(torch.finfo(weight.dtype).tiny).log().masked_fill(weight == 0, -torch.inf)


class MaskGuidedRegionEmbedding(nn.Module):
    def __init__(self, channels, embedding_dim, num_fg_nodes, num_bg_nodes, *, temperature=4.0):
        super().__init__()
        if any(type(count) is not int or count < 1 for count in (channels, embedding_dim, num_fg_nodes, num_bg_nodes)):
            raise ValueError("Region embedding dimensions and node counts must be positive integers")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Node pooling temperature must be finite and positive")
        self.num_fg_nodes, self.num_bg_nodes = num_fg_nodes, num_bg_nodes
        self.temperature = temperature
        # Bias-free linear projection commutes with weighted spatial pooling.
        self.foreground_projection = nn.Linear(channels, embedding_dim, bias=False)
        self.background_projection = nn.Linear(channels, embedding_dim, bias=False)
        self.node_identity = nn.Parameter(torch.empty(num_fg_nodes + num_bg_nodes, embedding_dim))
        nn.init.normal_(self.node_identity, std=0.02)

    def forward(self, features, foreground_masks, background_mask, attention, *, return_details=False):
        batch, _, height, width = features.shape
        foreground_shape = (batch, self.num_fg_nodes, height, width)
        if foreground_masks.shape != foreground_shape or attention.shape != foreground_shape:
            raise ValueError("Foreground masks and attention must match the configured foreground field shape")
        if background_mask.shape != (batch, 1, height, width):
            raise ValueError("Background mask must match the configured background field shape")

        dtype = _working_dtype(features)
        with torch.autocast(device_type=features.device.type, enabled=False):
            attention = attention.to(dtype)
            partitions = _background_partitions(height, width, self.num_bg_nodes, attention)
            fg_mask_logits = self.temperature * foreground_masks.to(dtype)
            bg_mask_logits = self.temperature * background_mask.to(dtype)
            pooling_weights = torch.cat([
                attention * fg_mask_logits.sigmoid(),
                partitions * bg_mask_logits.sigmoid(),
            ], dim=1)
            # Compute spatial assignments separately in log space, including
            # when all mask confidences are too small to pool a useful node.
            spatial_logits = torch.cat([
                _log_positive(attention) + F.logsigmoid(fg_mask_logits),
                _log_positive(partitions) + F.logsigmoid(bg_mask_logits),
            ], dim=1)
            spatial_weights = spatial_logits.softmax(dim=1)
            mass = pooling_weights.flatten(2).sum(dim=-1, keepdim=True)
            normalized = pooling_weights.flatten(2) / (mass + 1e-6)
            pooled = torch.bmm(normalized, features.to(dtype).flatten(2).transpose(1, 2))

        foreground, background = pooled.to(features.dtype).split([self.num_fg_nodes, self.num_bg_nodes], dim=1)
        nodes = torch.cat([self.foreground_projection(foreground), self.background_projection(background)], dim=1)
        nodes = nodes + self.node_identity.to(nodes.dtype)
        if return_details:
            return nodes, spatial_weights, {"node_pooling_weights": pooling_weights, "node_pooling_mass": mass}
        return nodes, spatial_weights


class NodeToSpatialProjection(nn.Module):
    def __init__(self, embedding_dim, channels):
        super().__init__()
        self.output_projection = nn.Conv2d(embedding_dim, channels, 1)

    def forward(self, updated_nodes, spatial_weights):
        batch, _, height, width = spatial_weights.shape
        dtype = _working_dtype(updated_nodes)
        with torch.autocast(device_type=updated_nodes.device.type, enabled=False):
            spatial = torch.bmm(updated_nodes.to(dtype).transpose(1, 2), spatial_weights.to(dtype).flatten(2))
        return self.output_projection(spatial.reshape(batch, -1, height, width).to(updated_nodes.dtype))


def _tanh_ratio(norm):
    return torch.where(norm < 1e-4, 1 - norm.square() / 3, norm.tanh() / norm.clamp_min(1e-4))


class PoincareBall:
    """Last-axis Poincaré operations with the conformal metric lambda(x)^2 I."""

    def __init__(self, curvature):
        if not math.isfinite(curvature) or curvature <= 0:
            raise ValueError("Poincaré curvature magnitude must be finite and positive")
        self.sqrt_curvature = math.sqrt(curvature)

    @staticmethod
    def _margin(value):
        return max(1e-5, 4 * torch.finfo(value.dtype).eps)

    @staticmethod
    def _norm(value):
        return torch.linalg.vector_norm(value, dim=-1, keepdim=True)

    def _project_unit(self, value):
        radius = 1 - self._margin(value)
        return value * (radius / self._norm(value).clamp_min(radius))

    def project(self, point):
        return self._project_unit(point * self.sqrt_curvature) / self.sqrt_curvature

    def exp(self, tangent):
        radius = self._norm(tangent) * self.sqrt_curvature
        return self.project(tangent * _tanh_ratio(radius))

    def log(self, point):
        point = self.project(point)
        radius = (self._norm(point) * self.sqrt_curvature).clamp_max(1 - self._margin(point))
        ratio = torch.where(radius < 1e-4, 1 + radius.square() / 3,
                            radius.atanh() / radius.clamp_min(1e-4))
        return point * ratio

    def add(self, left, right):
        x, y = left * self.sqrt_curvature, right * self.sqrt_curvature
        x_sq, y_sq = x.square().sum(-1, keepdim=True), y.square().sum(-1, keepdim=True)
        inner = (x * y).sum(-1, keepdim=True)
        # Equivalent to 1 + 2<x,y> + |x|²|y|², with a nonnegative
        # Gram determinant to avoid cancellation near opposite points.
        denominator = (1 + inner).square() + (x_sq * y_sq - inner.square()).clamp_min(0)
        numerator = (1 + 2 * inner + y_sq) * x + (1 - x_sq) * y
        return self._project_unit(numerator / denominator) / self.sqrt_curvature

    def distance(self, left, right):
        return 2 * self._norm(self.log(self.add(-left, right)))

    def interpolate(self, left, right, weight):
        relative = self.log(self.add(-left, right))
        return self.add(left, self.exp(weight * relative))

    def bound_tangent(self, tangent, bound):
        radius = self._norm(tangent) * (self.sqrt_curvature / bound)
        return tangent * _tanh_ratio(radius)


def _weighted_sum(nodes, weights):
    return (weights * nodes).sum(dim=1, keepdim=True)


def _frechet_mean(ball, children, weights, iterations, return_details):
    center = ball.exp(_weighted_sum(ball.log(children), weights))
    # A fixed unroll keeps backward and training/inference work predictable.
    # In coordinates transported to the origin the mean log is `direction`;
    # its intrinsic norm equals twice its coordinate norm.
    for index in range(iterations):
        relative = ball.log(ball.add(-center, children))
        direction = _weighted_sum(relative, weights)
        if index == 0 and return_details:
            initial_residual = 2 * ball._norm(direction)
        radius = 2 * ball.sqrt_curvature * (ball._norm(relative) + ball._norm(direction))
        # For 1/2 d² the Hessian eigenvalues are bounded by r coth(r),
        # r = sqrt(c) d. The triangle inequality bounds r along this step.
        step = _weighted_sum(_tanh_ratio(radius).reciprocal(), weights).reciprocal()
        center = ball.add(center, ball.exp(step * direction))
    if return_details:
        relative = ball.log(ball.add(-center, children))
        residual = 2 * ball._norm(_weighted_sum(relative, weights))
        return center, (initial_residual.squeeze(-1), residual.squeeze(-1))
    return center, None


class HyperbolicHierarchicalRelationModeling(nn.Module):
    """Learned region→group→scene aggregation and scene→group→region updates."""

    def __init__(self, embedding_dim, num_fg_nodes, num_bg_nodes, *, curvature=1.0,
                 frechet_iterations=4, tangent_bound=1.0, geometry="hyperbolic", hierarchy_enabled=True):
        super().__init__()
        if any(type(count) is not int or count < 1 for count in (embedding_dim, num_fg_nodes, num_bg_nodes, frechet_iterations)):
            raise ValueError("Relation dimensions, node counts, and Fréchet iterations must be positive integers")
        if not math.isfinite(tangent_bound) or tangent_bound <= 0:
            raise ValueError("Tangent bound must be finite and positive")
        if geometry not in {"euclidean", "hyperbolic"}:
            raise ValueError("Relation geometry must be euclidean or hyperbolic")
        self.num_fg_nodes, self.num_bg_nodes = num_fg_nodes, num_bg_nodes
        self.embedding_dim = embedding_dim
        self.geometry, self.hierarchy_enabled = geometry, hierarchy_enabled
        self.frechet_iterations, self.tangent_bound = frechet_iterations, tangent_bound
        self.ball = PoincareBall(curvature)
        self.node_shift = nn.Parameter(torch.empty(embedding_dim))
        nn.init.normal_(self.node_shift, std=0.01 / math.sqrt(embedding_dim))
        if hierarchy_enabled:
            self.region_score = nn.Linear(embedding_dim, 1, bias=False)
            self.root_score = nn.Linear(embedding_dim, 1, bias=False)
            self.group_gate = nn.Linear(2 * embedding_dim, 1)
            self.region_gate = nn.Linear(2 * embedding_dim, 1)

    def _tangent(self, nodes):
        return self.ball.log(nodes) if self.geometry == "hyperbolic" else nodes

    def _aggregate(self, nodes, scores, return_details):
        weights = scores.softmax(dim=1)
        if self.geometry == "hyperbolic":
            return _frechet_mean(self.ball, nodes, weights, self.frechet_iterations, return_details)
        return _weighted_sum(nodes, weights), None

    def _score(self, nodes, layer):
        return layer(self._tangent(nodes).to(layer.weight.dtype)).to(nodes.dtype)

    def _update(self, nodes, context, layer):
        context = context.expand_as(nodes)
        pair = torch.cat([self._tangent(nodes), self._tangent(context)], dim=-1)
        gate = layer(pair.to(layer.weight.dtype)).to(nodes.dtype).sigmoid()
        if self.geometry == "hyperbolic":
            return self.ball.interpolate(nodes, context, gate)
        return torch.lerp(nodes, context, gate)

    def forward(self, embeddings, *, return_details=False):
        if embeddings.ndim != 3 or embeddings.shape[1:] != (self.num_fg_nodes + self.num_bg_nodes, self.embedding_dim):
            raise ValueError("Expected B x (foreground + background nodes) x embedding dimension")
        hyperbolic = self.geometry == "hyperbolic"
        dtype = torch.float64 if hyperbolic else _working_dtype(embeddings)
        details = {}
        # Only the compact node tensors enter FP64. Scorers and gates keep
        # their parameter dtype, and the final tangent nodes return to AMP.
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            tangent = self.ball.bound_tangent(embeddings.to(dtype), self.tangent_bound)
            shift = self.ball.bound_tangent(self.node_shift.to(dtype), self.tangent_bound / 4)
            # A shared node-wise displacement retains an actual hyperbolic
            # operation in the no-hierarchy control without mixing any leaves.
            nodes = self.ball.add(self.ball.exp(tangent), self.ball.exp(shift)) if hyperbolic else tangent + shift
            updated = nodes
            if self.hierarchy_enabled:
                counts = [self.num_fg_nodes, self.num_bg_nodes]
                foreground, background = nodes.split(counts, dim=1)
                fg_scores, bg_scores = self._score(nodes, self.region_score).split(counts, dim=1)
                fg_group, fg_residuals = self._aggregate(foreground, fg_scores, return_details)
                bg_group, bg_residuals = self._aggregate(background, bg_scores, return_details)
                groups = torch.cat([fg_group, bg_group], dim=1)
                root, root_residuals = self._aggregate(groups, self._score(groups, self.root_score), return_details)
                enriched = self._update(groups, root, self.group_gate)
                parent = torch.cat([enriched[:, :1].expand_as(foreground), enriched[:, 1:].expand_as(background)], dim=1)
                updated = self._update(nodes, parent, self.region_gate)
                if return_details:
                    details.update(foreground_group=fg_group, background_group=bg_group, scene_root=root)
                    if hyperbolic:
                        diagnostics = [fg_residuals, bg_residuals, root_residuals]
                        details["frechet_initial_residuals"] = torch.cat([item[0] for item in diagnostics], dim=1)
                        details["frechet_residuals"] = torch.cat([item[1] for item in diagnostics], dim=1)

            output = self._tangent(updated).to(embeddings.dtype)
            if not torch.isfinite(output).all():
                raise FloatingPointError("Non-finite hierarchical region nodes")
        if return_details:
            if hyperbolic:
                details.update(hyperbolic_nodes=nodes, updated_hyperbolic_nodes=updated)
            return output, details
        return output
