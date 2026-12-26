"""Retinex-guided manuscript generator and prospective region hierarchy.

Channel counts/depths are engineering choices, not recovered paper weights.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.ops import DeformConv2d

from .modules.manuscript_fusion import GeodesicDualSpaceFusion, HierarchicalFeatureFusion
from .modules.manuscript_hierarchy import (
    HyperbolicHierarchicalRelationModeling,
    MaskGuidedRegionEmbedding,
    NodeToSpatialProjection,
)
from .modules.manuscript_retinex import ManuscriptRetinex


ARCHITECTURE_MODES = (
    "legacy_radial",
    "euclidean_hierarchy",
    "hyperbolic_no_hierarchy",
    "hyperbolic_hierarchy_no_gate",
    "hyperbolic_hierarchy",
    "hyperbolic_hierarchy_late",
    "hyperbolic_hierarchy_only",
    "flat_region_readout",
    "local_branch_only",
)

# Persist the identities of new architectures independently of configuration
# and state-dict key overlap. Legacy states keep their original schema.
_HIERARCHY_STATE_CODES = {
    "euclidean_hierarchy": 2,
    "hyperbolic_no_hierarchy": 4,
    "hyperbolic_hierarchy_no_gate": 6,
    "hyperbolic_hierarchy": 8,
    "hyperbolic_hierarchy_late": 10,
    "hyperbolic_hierarchy_only": 12,
    "flat_region_readout": 14,
    "local_branch_only": 16,
}


class ConvNeXtV2Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.expand = nn.Conv2d(channels, 4 * channels, 1)
        self.contract = nn.Conv2d(4 * channels, channels, 1)
        self.grn_scale = nn.Parameter(torch.zeros(1, 4 * channels, 1, 1))
        self.grn_bias = nn.Parameter(torch.zeros(1, 4 * channels, 1, 1))

    def forward(self, value):
        residual = value
        value = self.spatial(value)
        value = self.norm(value.movedim(1, -1)).movedim(-1, 1)
        value = F.gelu(self.expand(value))
        response = torch.linalg.vector_norm(value, dim=(-2, -1), keepdim=True)
        normalized_response = response / (response.mean(1, keepdim=True) + 1e-6)
        value = value + self.grn_scale * value * normalized_response + self.grn_bias
        return residual + self.contract(value)


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, value):
        return self.norm(value.movedim(1, -1)).movedim(-1, 1)


class FeaturePyramid(nn.Module):
    def __init__(self, input_channels, widths, depths):
        super().__init__()
        self.stages = nn.ModuleList()
        previous = input_channels
        for index, (width, depth) in enumerate(zip(widths, depths)):
            stride = 4 if index == 0 else 2
            downsample = [nn.Conv2d(previous, width, stride, stride), ChannelLayerNorm(width)] if index == 0 else [ChannelLayerNorm(previous), nn.Conv2d(previous, width, stride, stride)]
            self.stages.append(nn.Sequential(*downsample,
                *[ConvNeXtV2Block(width) for _ in range(depth)]))
            previous = width

    def forward(self, value):
        outputs = []
        for stage in self.stages:
            value = stage(value)
            outputs.append(value)
        return outputs


class IlluminationGatedAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.visible, self.illumination = nn.Conv2d(channels, channels, 1), nn.Conv2d(channels, channels, 1)
        self.gate = nn.Conv2d(2 * channels, channels, 1)
        self.spatial = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.GELU(), nn.Conv2d(channels, channels, 1))
        self.residual_gate, self.residual_value = nn.Conv2d(channels, channels, 1), nn.Conv2d(channels, channels, 1)

    def forward(self, visible, illumination):
        visible, illumination = self.visible(visible).tanh(), self.illumination(illumination).tanh()
        gate = self.gate(torch.cat([visible, illumination], dim=1)).sigmoid()
        feature = visible * gate * self.spatial(illumination * gate).sigmoid()
        return feature + self.residual_gate(feature).sigmoid().square() * self.residual_value(feature).tanh()


class AtrousContext(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=rate, dilation=rate) for rate in (1, 3, 5)])
        self.merge = nn.Conv2d(3 * channels, channels, 1)

    def forward(self, value):
        return self.merge(torch.cat([F.gelu(branch(value)) for branch in self.branches], dim=1))


class LearnedDeformableConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.offsets = nn.Conv2d(channels, 18, 3, padding=1)
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.offsets.bias)
        self.convolution = DeformConv2d(channels, channels, 3, padding=1)

    def forward(self, value):
        return self.convolution(value, self.offsets(value))


class ReflectancePriorAttention(nn.Module):
    def __init__(self, low_channels, channels, heads, query_chunk_size=0):
        super().__init__()
        self.heads = heads
        self.query_chunk_size = query_chunk_size
        self.upsample = nn.Sequential(nn.Conv2d(low_channels, channels * 4, 1), nn.PixelShuffle(2))
        self.high = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.LeakyReLU(.2))
        self.high_context, self.prior_context = AtrousContext(channels), AtrousContext(channels)
        self.deform = nn.ModuleList([LearnedDeformableConv(channels) for _ in range(3)])
        self.merge = nn.Conv2d(3 * channels, channels, 1)
        self.query_key_value = nn.Conv2d(channels, 3 * channels, 1)
        self.prior_value = nn.Conv2d(channels, channels, 1)
        self.output = nn.Conv2d(channels, channels, 1)

    def forward(self, low, high, reflectance):
        low = self.upsample(low)
        high = self.high_context(self.high(high))
        prior = self.prior_context(reflectance)
        branches = [low + prior, high + prior, low + high + prior]
        fused = self.merge(torch.cat([layer(value) for layer, value in zip(self.deform, branches)], dim=1))
        batch, channels, height, width = fused.shape
        query, key, value = self.query_key_value(fused).chunk(3, dim=1)
        value = value * self.prior_value(reflectance).sigmoid()
        def heads(tensor):
            return tensor.reshape(batch, self.heads, channels // self.heads, height * width).transpose(-2, -1)
        query, key, value = heads(query), heads(key), heads(value)
        if self.query_chunk_size and query.shape[-2] > self.query_chunk_size:
            # Every query still attends to ALL keys: exact global attention.
            # Recompute each chunk in backward instead of retaining N x N scores.
            chunks = []
            for part in query.split(self.query_chunk_size, dim=-2):
                if torch.is_grad_enabled() and any(t.requires_grad for t in (part, key, value)):
                    attended_part = checkpoint(F.scaled_dot_product_attention, part, key, value,
                                               use_reentrant=False, preserve_rng_state=False)
                else:
                    attended_part = F.scaled_dot_product_attention(part, key, value)
                chunks.append(attended_part)
            attended = torch.cat(chunks, dim=-2)
        else:
            attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(-2, -1).reshape(batch, channels, height, width)
        return fused + self.output(attended)


class PlainSkipFusion(nn.Module):
    """Prospective w/o RPA: ordinary upsample + visual skip convolution."""

    def __init__(self, low_channels, channels):
        super().__init__()
        self.upsample = nn.Sequential(nn.Conv2d(low_channels, channels * 4, 1), nn.PixelShuffle(2))
        self.merge = nn.Sequential(nn.Conv2d(2 * channels, channels, 3, padding=1), nn.GELU())

    def forward(self, low, high, reflectance):
        # Retain the common call signature; this replacement does not use RPA's
        # per-scale reflectance modulation, deformable convolutions or QK/AV.
        return self.merge(torch.cat([self.upsample(low), high], dim=1))


class RetinexGuidedHyperbolicGenerator(nn.Module):
    """Pool 4+4 region nodes by default and fuse the HHRM readout with TAFF."""

    def __init__(self, *, widths=(40, 80, 160, 320), depths=(2, 2, 6, 2),
                 feature_channels=64, masks=None, attention_heads=4, curvature=1., tangent_bound=.5, pinn=None,
                 attention_query_chunk_size=0, fusion_variant="full", rpa_variant="full",
                 architecture_mode="hyperbolic_hierarchy", hyperbolic_curvature=None,
                 hyperbolic_embedding_dim=None, num_fg_nodes=None, num_bg_nodes=4,
                 hierarchy_depth=3, frechet_iterations=4, node_pool_temperature=4.,
                 hierarchical_gate_enabled=None, ig_sagn_variant="full", mask_head_variant="full"):
        super().__init__()
        if architecture_mode not in ARCHITECTURE_MODES:
            raise ValueError(f"architecture_mode must be one of {', '.join(ARCHITECTURE_MODES)}")
        if num_fg_nodes is not None and (type(num_fg_nodes) is not int or num_fg_nodes < 1):
            raise ValueError("num_fg_nodes must be a positive integer")
        if masks is not None and num_fg_nodes is not None and masks != num_fg_nodes:
            raise ValueError("num_fg_nodes must match masks when both are specified")
        if masks is None:
            masks = 4 if num_fg_nodes is None else num_fg_nodes
        if len(widths) != 4 or len(depths) != 4 or any(type(v) is not int or v < 1 for v in (*widths, *depths, feature_channels, masks, attention_heads)):
            raise ValueError("Specify four positive encoder widths/depths and positive feature/mask/head counts")
        if any(width % attention_heads for width in widths):
            raise ValueError("Encoder widths must be divisible by attention_heads")
        if type(attention_query_chunk_size) is not int or attention_query_chunk_size < 0:
            raise ValueError("attention_query_chunk_size must be a nonnegative integer")
        if rpa_variant not in {"full", "plain_skip"}:
            raise ValueError("RPA variant must be full or plain_skip")
        legacy = architecture_mode == "legacy_radial"
        if ig_sagn_variant not in {"full", "uniform"} or mask_head_variant not in {"full", "plain"}:
            raise ValueError("IG-SAGN must be full or uniform and mask head must be full or plain")
        uniform_attention = ig_sagn_variant == "uniform"
        plain_mask_head = mask_head_variant == "plain"
        if legacy and (uniform_attention or plain_mask_head):
            raise ValueError("The manuscript IG-SAGN and mask head controls require a nonlegacy architecture")
        if not legacy and fusion_variant != "full":
            raise ValueError("fusion_variant applies only to legacy_radial")
        if type(hierarchy_depth) is not int or hierarchy_depth != 3:
            raise ValueError("hierarchy_depth must be 3 for the fixed scene/group/region topology")
        if hierarchical_gate_enabled is not None and type(hierarchical_gate_enabled) is not bool:
            raise ValueError("hierarchical_gate_enabled must be boolean")
        bypass_taff = architecture_mode == "hyperbolic_hierarchy_only"
        local_only = architecture_mode == "local_branch_only"
        without_gate = bypass_taff or local_only or architecture_mode == "hyperbolic_hierarchy_no_gate"
        if without_gate and hierarchical_gate_enabled is True:
            raise ValueError(f"{architecture_mode} requires hierarchical_gate_enabled=false")
        gate_enabled = not (legacy or without_gate) and hierarchical_gate_enabled is not False
        if architecture_mode == "hyperbolic_hierarchy" and not gate_enabled:
            architecture_mode = "hyperbolic_hierarchy_no_gate"
        use_regions = not (legacy or local_only)
        use_relations = use_regions and architecture_mode != "flat_region_readout"
        hyperbolic = use_relations and architecture_mode != "euclidean_hierarchy"
        hierarchy = use_relations and architecture_mode != "hyperbolic_no_hierarchy"
        embedding_dim = feature_channels if hyperbolic_embedding_dim is None else hyperbolic_embedding_dim
        curvature = curvature if hyperbolic_curvature is None else hyperbolic_curvature
        self.architecture_mode = architecture_mode
        self.rpa_variant = rpa_variant
        self.ig_sagn_variant = ig_sagn_variant
        self.mask_head_variant = mask_head_variant
        self.retinex = ManuscriptRetinex(pinn)
        self.visible_encoder = FeaturePyramid(3, widths, depths)
        if not uniform_attention:
            self.illumination_encoder = FeaturePyramid(1, widths, depths)
        self.reflectance_encoder = FeaturePyramid(3, widths, depths)
        if not uniform_attention:
            self.illumination_attention = nn.ModuleList([IlluminationGatedAttention(width) for width in widths])
            self.scale_projections = nn.ModuleList([nn.Conv2d(width, feature_channels, 1) for width in widths])
            self.semantic_context = AtrousContext(feature_channels)
            self.semantic_merge = nn.Conv2d(4 * feature_channels, feature_channels, 1)
            self.semantic_logits = nn.Conv2d(feature_channels, masks, 1)
        self.rpa = nn.ModuleList([
            ReflectancePriorAttention(widths[i+1], widths[i], attention_heads, attention_query_chunk_size)
            if rpa_variant == "full" else PlainSkipFusion(widths[i+1], widths[i])
            for i in range(3)])
        if plain_mask_head:
            self.mask_head = nn.Conv2d(widths[0], masks + 1, 1)
        else:
            self.mask_decoder = nn.ModuleList([ConvNeXtV2Block(widths[i]) for i in range(3)])
            self.mask_head = nn.ConvTranspose2d(widths[0], masks + 1, 4, stride=2, padding=1)
        self.visible_projection = nn.Conv2d(widths[0], feature_channels, 1)
        if legacy:
            self.fusion = GeodesicDualSpaceFusion(feature_channels, curvature=curvature, tangent_bound=tangent_bound,
                                                 variant=fusion_variant)
        else:
            if use_regions:
                self.region_embedding = MaskGuidedRegionEmbedding(
                    feature_channels, embedding_dim, masks, num_bg_nodes, temperature=node_pool_temperature,
                )
                if use_relations:
                    self.relation_model = HyperbolicHierarchicalRelationModeling(
                        embedding_dim, masks, num_bg_nodes, curvature=curvature, tangent_bound=tangent_bound,
                        frechet_iterations=frechet_iterations, geometry="hyperbolic" if hyperbolic else "euclidean",
                        hierarchy_enabled=hierarchy,
                    )
                self.node_to_spatial = NodeToSpatialProjection(embedding_dim, feature_channels)
            if not bypass_taff:
                self.fusion = HierarchicalFeatureFusion(feature_channels, gate_enabled=gate_enabled)
            # High bits identify the component controls without renumbering old checkpoints.
            state_code = _HIERARCHY_STATE_CODES[architecture_mode] + int(gate_enabled)
            state_code += 32 * int(uniform_attention) + 64 * int(plain_mask_head)
            self.register_buffer("_hierarchy_state_code", torch.tensor(state_code, dtype=torch.int64))
        self.decoder = nn.Sequential(ConvNeXtV2Block(feature_channels), nn.Conv2d(feature_channels, 4 * feature_channels, 1),
            nn.PixelShuffle(2), nn.GELU(), nn.Conv2d(feature_channels, 1, 3, padding=1), nn.Tanh())
        num_regions = masks + num_bg_nodes if use_regions else 0
        region_source = "F_loc" if architecture_mode == "hyperbolic_hierarchy_late" else "F_vis"
        self._architecture_metadata = {
            "architecture_mode": architecture_mode,
            "feature_channels": feature_channels,
            "num_foreground_masks": masks,
            "hyperbolic_embedding_dim": embedding_dim if use_regions else None,
            "num_fg_nodes": masks if use_regions else 0,
            "num_bg_nodes": num_bg_nodes if use_regions else 0,
            "num_region_nodes": num_regions,
            "num_hyperbolic_nodes": num_regions + (3 if hierarchy else 0) if hyperbolic else 0,
            "hierarchy_depth": hierarchy_depth if hierarchy else 0,
            "frechet_iterations": frechet_iterations if hyperbolic and hierarchy else 0,
            "hyperbolic_curvature": float(curvature) if legacy or hyperbolic else None,
            "node_tangent_bound": float(tangent_bound) if use_relations else None,
            "node_tangent_max_norm": float(tangent_bound) / math.sqrt(curvature) if use_relations else None,
            "node_pool_temperature": float(node_pool_temperature) if use_regions else None,
            "hierarchical_gate_enabled": gate_enabled,
            "region_feature_source": region_source if use_regions else None,
        }
        if bypass_taff:
            self._architecture_metadata["decoder_feature_source"] = "F_hyp"
        if local_only:
            self._architecture_metadata["decoder_feature_source"] = "F_loc"
        if architecture_mode == "flat_region_readout":
            self._architecture_metadata["spatial_readout_source"] = "region_embeddings"
        if uniform_attention:
            self._architecture_metadata["ig_sagn_variant"] = ig_sagn_variant
        if plain_mask_head:
            self._architecture_metadata["mask_head_variant"] = mask_head_variant
        self.freeze_retinex()

    def architecture_metadata(self):
        return dict(self._architecture_metadata)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys,
                              unexpected_keys, error_msgs):
        key = prefix + "_hierarchy_state_code"
        expected = getattr(self, "_hierarchy_state_code", None)
        stored = state_dict.get(key)
        if expected is None:
            matches = stored is None
        else:
            matches = (isinstance(stored, torch.Tensor) and stored.dtype == torch.int64
                       and stored.shape == expected.shape and stored.item() == expected.item())
        if not matches:
            raise RuntimeError(
                f"Checkpoint architecture is incompatible with {self.architecture_mode} and its configured TAFF gate. "
                "Load weights using the saved architecture configuration."
            )
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys,
                                      unexpected_keys, error_msgs)

    def freeze_retinex(self):
        self.retinex.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.retinex.eval()
        return self

    def _hierarchical_features(self, features, masks, attention, details):
        regions = self.region_embedding(features, masks[:, :-1], masks[:, -1:], attention,
                                        return_details=details is not None)
        embeddings, spatial_weights = regions[:2]
        if self.architecture_mode == "flat_region_readout":
            updated, relations = embeddings, {}
        elif details is None:
            updated = self.relation_model(embeddings)
        else:
            updated, relations = self.relation_model(embeddings, return_details=True)
        if details is not None:
            details.update(regions[2], **relations, node_embeddings=embeddings,
                           updated_node_embeddings=updated, spatial_weights=spatial_weights)
        return self.node_to_spatial(updated, spatial_weights)

    def _semantic_attention(self, visible_features, illumination, masks):
        if self.ig_sagn_variant == "uniform":
            foreground = masks[:, :-1]
            return torch.full_like(foreground, 1 / foreground.shape[1])
        illumination_features = self.illumination_encoder(illumination)
        size = visible_features[0].shape[-2:]
        semantic = [F.interpolate(projection(attention(v, light)), size=size, mode="bilinear", align_corners=False)
            for projection, attention, v, light in zip(self.scale_projections, self.illumination_attention,
                                                       visible_features, illumination_features)]
        semantic = self.semantic_context(self.semantic_merge(torch.cat(semantic, dim=1)))
        return F.interpolate(self.semantic_logits(semantic), size=masks.shape[-2:], mode="bilinear",
                             align_corners=False).softmax(dim=1)

    def forward(self, visible, *, return_details=False):
        if visible.ndim != 4 or visible.shape[1] != 3 or min(visible.shape[-2:]) < 32 or any(size % 32 for size in visible.shape[-2:]):
            raise ValueError("RG-HSG requires Bx3xHxW, H/W multiples of 32")
        if not torch.isfinite(visible).all() or (visible < 0).any() or (visible > 1).any():
            raise ValueError("RG-HSG visible surface-reflectance representation must be finite in [0, 1]")
        with torch.no_grad():
            priors = self.retinex(visible)
        visible_features = self.visible_encoder(visible)
        reflectance_features = self.reflectance_encoder(priors.reflectance)
        decoded = visible_features[-1] + reflectance_features[-1]
        for index in (2, 1, 0):
            decoded = self.rpa[index](decoded, visible_features[index], reflectance_features[index])
            if self.mask_head_variant == "full":
                decoded = self.mask_decoder[index](decoded)
        masks = self.mask_head(decoded)
        if self.mask_head_variant == "plain":
            masks = F.interpolate(masks, scale_factor=2, mode="bilinear", align_corners=False)
        masks = masks.tanh()
        attention = self._semantic_attention(visible_features, priors.illumination, masks)
        features = F.interpolate(self.visible_projection(visible_features[0]), size=masks.shape[-2:], mode="bilinear", align_corners=False)
        foreground = features * (masks[:, :-1] * attention).sum(dim=1, keepdim=True)
        background = features * masks[:, -1:]
        details = {"attention": attention, "masks": masks, "foreground": foreground,
                   "background": background} if return_details else None
        if self.architecture_mode == "legacy_radial":
            fusion = self.fusion(background, foreground, return_details=return_details)
        elif self.architecture_mode == "hyperbolic_hierarchy_only":
            spatial_readout = self._hierarchical_features(features, masks, attention, details)
            fusion = (spatial_readout, {"F_hyp": spatial_readout}) if return_details else spatial_readout
        elif self.architecture_mode == "local_branch_only":
            local = self.fusion.local_features(foreground, background)
            fusion = (local, {"F_loc": local}) if return_details else local
        else:
            if self.architecture_mode == "hyperbolic_hierarchy_late":
                def hierarchical(local):
                    return self._hierarchical_features(local, masks, attention, details)
            else:
                hierarchical = self._hierarchical_features(features, masks, attention, details)
            fusion = self.fusion(foreground, background, hierarchical, return_details=return_details)
        if details is None:
            return self.decoder(fusion)
        fused, fusion_details = fusion
        details.update(fusion_details)
        if self.architecture_mode != "legacy_radial":
            details.update(F_fg=foreground, F_bg=background, F_fuse=fused)
        return self.decoder(fused), details
