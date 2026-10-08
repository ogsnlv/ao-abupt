"""2D, operating-condition-aware AB-UPT adaptation.

Adapted from Emmi AI AB-UPT. Uses the pinned original architecture modules
in ``ab_upt._vendor``; see its LICENSE, Notice and PROVENANCE.json.
Modifications: 2D targets, operating-condition embedding, signed coordinates,
and optional activation checkpointing.
"""

from functools import partial

import einops
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ab_upt._vendor.modules.attention import (
    AnchorAttention,
    SharedweightsCrossattnAttention,
    SharedweightsSplitattnAttention,
)
from ab_upt._vendor.modules.blocks import PerceiverBlock, TransformerBlock
from ab_upt._vendor.modules.continuous_sincos_embed import ContinuousSincosEmbed
from ab_upt._vendor.modules.rope_frequency import RopeFrequency
from ab_upt._vendor.modules.supernode_pooling_posonly import SupernodePoolingPosonly
from aerofoam_upt.physics import FLOW_CONVENTION


class AnchoredBranchedUPT(nn.Module):
    def __init__(
        self,
        # problem dimensions
        ndim: int = 2,  # x/c and z/c for the 2D airfoil plane
        input_dim: int = 2,  # coordinate dimensionality
        output_dim_surface: int = 3,  # Cp and two body-traction components
        output_dim_volume: int = 4,  # Cp, (u_x,u_z)/Uinf, and omega_y*c/Uinf
        # model
        dim: int = 192,  # dimension of a ViT-tiny
        geometry_depth: int = 1,  # 1 transformer block after supernode pooling to encode the geometry
        num_heads: int = 3,  # number of attention heads in a ViT-tiny
        # "p": weight-shared cross-attention block to the geometry branch outputs
        # "s" weight-shared split attention block within surface/volume
        # "c" weight-shared cross-attention block between surface/volume
        blocks: str = "pscscs",
        num_volume_blocks: int = 6,  # 6 modality-specific self-attention blocks
        num_surface_blocks: int = 6,  # 6 modality-specific self-attention blocks
        radius: float = 0.25,  # radius for supernode pooling
        condition_dim: int = 5,  # logRe, Ma, sin(alpha), cos(alpha), logTu
        gradient_checkpointing: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.gradient_checkpointing = gradient_checkpointing
        self.flow_convention = FLOW_CONVENTION
        if dim % num_heads or (dim // num_heads) % 4:
            raise ValueError("dim / num_heads must be divisible by 4 for 2D RoPE")
        self.rope = RopeFrequency(dim=dim // num_heads, ndim=input_dim, assert_positive=False)
        # geometry
        self.encoder = SupernodePoolingPosonly(
            hidden_dim=dim,
            ndim=ndim,
            radius=radius,
            mode="relpos",
        )
        self.encoder.pos_embed.assert_positive = False
        self.geometry_blocks = nn.ModuleList(
            [
                TransformerBlock(dim=dim, num_heads=num_heads)
                for _ in range(geometry_depth)
            ],
        )
        # pos_embed with separate MLP for surface/volume
        self.pos_embed = ContinuousSincosEmbed(dim=dim, ndim=ndim, assert_positive=False)
        self.surface_bias = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.volume_bias = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.condition_embed = nn.Sequential(
            nn.Linear(condition_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # weight-shared blocks
        self.blocks = nn.ModuleList()
        for block in blocks:
            if block == "s":
                # weight-shared self-attention within surface/volume tokens
                block_ctor = partial(TransformerBlock, attn_ctor=SharedweightsSplitattnAttention)
            elif block == "c":
                # weight-shared cross-attention between surface/volume tokens
                block_ctor = partial(TransformerBlock, attn_ctor=SharedweightsCrossattnAttention)
            elif block == "p":
                # weight-shared cross-attention from surface/volume tokens to geometry tokens
                block_ctor = PerceiverBlock
            else:
                raise NotImplementedError
            self.blocks.append(block_ctor(dim=dim, num_heads=num_heads))
        # surface-specific blocks
        self.surface_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    attn_ctor=AnchorAttention,
                )
                for _ in range(num_surface_blocks)
            ],
        )
        # volume-specific blocks
        self.volume_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    attn_ctor=AnchorAttention,
                )
                for _ in range(num_volume_blocks)
            ],
        )
        # final linear projections
        self.surface_decoder = nn.Linear(dim, output_dim_surface)
        self.volume_decoder = nn.Linear(dim, output_dim_volume)

        # init weights
        # (there are only nn.Linear and nn.LayerNorm in AB-UPT, layernorms are initialized correctly by default)
        def init_weights(m: nn.Module) -> None:
            if isinstance(m, nn.Linear):
                torch.nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)

        self.apply(init_weights)

    def _apply_block(self, block, *args, **kwargs):
        if self.gradient_checkpointing and self.training:
            return checkpoint(block, *args, use_reentrant=False, **kwargs)
        return block(*args, **kwargs)

    def forward(
        self,
        # geometry
        geometry_position: torch.Tensor,
        geometry_supernode_idx: torch.Tensor,
        geometry_batch_idx: torch.Tensor | None,
        flow_condition: torch.Tensor,
        # anchors
        surface_anchor_position: torch.Tensor,
        volume_anchor_position: torch.Tensor,
        # queries
        surface_query_position: torch.Tensor | None = None,
        volume_query_position: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # outputs/kwargs
        outputs = {}
        geometry_attn_kwargs = {}
        surface_decoder_attn_kwargs = {}
        volume_decoder_attn_kwargs = {}
        geometry_perceiver_attn_kwargs = {}
        shared_attn_kwargs = {}

        # create split sizes + optionally concat query positions
        num_surface_anchor_positions = surface_anchor_position.size(1)
        num_volume_anchor_positions = volume_anchor_position.size(1)
        if surface_query_position is None and volume_query_position is None:
            # no queries
            split_size = [surface_anchor_position.size(1), volume_anchor_position.size(1)]
            surface_position_all = surface_anchor_position
            volume_position_all = volume_anchor_position
        elif surface_query_position is not None and volume_query_position is not None:
            # surface and volume queries
            split_size = [
                surface_anchor_position.size(1),
                surface_query_position.size(1),
                volume_anchor_position.size(1),
                volume_query_position.size(1),
            ]
            surface_decoder_attn_kwargs["num_anchor_tokens"] = surface_anchor_position.size(1)
            volume_decoder_attn_kwargs["num_anchor_tokens"] = volume_anchor_position.size(1)
            surface_position_all = torch.concat([surface_anchor_position, surface_query_position], dim=1)
            volume_position_all = torch.concat([volume_anchor_position, volume_query_position], dim=1)
        else:
            raise NotImplementedError

        # rope frequencies
        assert geometry_batch_idx is None or geometry_batch_idx.unique().numel() == 1, "batch_size > 1 not supported"
        geometry_rope = self.rope(geometry_position[geometry_supernode_idx].unsqueeze(0))
        geometry_attn_kwargs["freqs"] = geometry_rope
        rope_surface_all = self.rope(surface_position_all)
        rope_volume_all = self.rope(volume_position_all)
        rope_all = torch.concat([rope_surface_all, rope_volume_all], dim=1)
        surface_decoder_attn_kwargs["freqs"] = rope_surface_all
        geometry_perceiver_attn_kwargs["q_freqs"] = rope_all
        geometry_perceiver_attn_kwargs["k_freqs"] = geometry_rope
        volume_decoder_attn_kwargs["freqs"] = rope_volume_all
        shared_attn_kwargs["freqs"] = rope_all

        # encode geometry
        x = self.encoder(
            input_pos=geometry_position,
            supernode_idx=geometry_supernode_idx,
            batch_idx=geometry_batch_idx,
        )
        for block in self.geometry_blocks:
            x = self._apply_block(block, x, attn_kwargs=geometry_attn_kwargs)
        geometry_encoding = x

        # shared-weights model (all tokens are concatenated into a single sequence for high GPU utilization)
        assert surface_position_all.ndim == 3 and volume_position_all.ndim == 3
        surface_all_pos_embed = self.surface_bias(self.pos_embed(surface_position_all))
        volume_all_pos_embed = self.volume_bias(self.pos_embed(volume_position_all))
        if flow_condition.ndim == 1:
            flow_condition = flow_condition.unsqueeze(0)
        if flow_condition.ndim != 2 or flow_condition.size(0) != surface_position_all.size(0):
            raise ValueError(
                "flow_condition must have shape [batch, condition_dim] and match the point batch"
            )
        condition_token = self.condition_embed(flow_condition).unsqueeze(1)
        surface_all_pos_embed = surface_all_pos_embed + condition_token
        volume_all_pos_embed = volume_all_pos_embed + condition_token
        x = torch.concat([surface_all_pos_embed, volume_all_pos_embed], dim=1)
        for block in self.blocks:
            if isinstance(block, TransformerBlock):
                if len(split_size) == 4:
                    # anchors + queries
                    x = self._apply_block(block,
                        x,
                        attn_kwargs=dict(split_size=split_size, **shared_attn_kwargs),
                    )
                elif len(split_size) == 2:
                    # anchors only
                    x = self._apply_block(block, x, attn_kwargs=dict(split_size=split_size, **shared_attn_kwargs))
                else:
                    raise NotImplementedError
            elif isinstance(block, PerceiverBlock):
                # cross attention to geometry outputs
                x = self._apply_block(block, q=x, kv=geometry_encoding, attn_kwargs=geometry_perceiver_attn_kwargs)
            else:
                raise NotImplementedError

        # split into surface/volume tokens for modality-specific blocks
        if surface_query_position is None and volume_query_position is None:
            # no queries
            x_surface, x_volume = x.split(split_size, dim=1)
        elif surface_query_position is not None and volume_query_position is not None:
            # surface + volume queries
            x_surface, x_volume = x.split([split_size[0] + split_size[1], split_size[2] + split_size[3]], dim=1)
        else:
            raise NotImplementedError
        assert x_surface.size(1) == surface_position_all.size(1)
        assert x_volume.size(1) == volume_position_all.size(1)

        # surface blocks
        x = x_surface
        for block in self.surface_blocks:
            x = self._apply_block(block, x, attn_kwargs=dict(**surface_decoder_attn_kwargs))
        x = self.surface_decoder(x)
        # convert to sparse tensor
        if surface_query_position is None:
            outputs["surface_anchor_pressure"] = einops.rearrange(x[:, :, :1], "bs seqlen dim -> (bs seqlen) dim")
            outputs["surface_anchor_wallshearstress"] = einops.rearrange(
                x[:, :, 1:],
                "bs seqlen dim -> (bs seqlen) dim",
            )
        else:
            x_surface_anchor = x[:, :num_surface_anchor_positions]
            x_surface_query = x[:, num_surface_anchor_positions:]
            outputs["surface_anchor_pressure"] = einops.rearrange(
                x_surface_anchor[:, :, :1],
                "bs seqlen dim -> (bs seqlen) dim",
            )
            outputs["surface_anchor_wallshearstress"] = einops.rearrange(
                x_surface_anchor[:, :, 1:],
                "bs seqlen dim -> (bs seqlen) dim",
            )
            outputs["surface_query_pressure"] = einops.rearrange(
                x_surface_query[:, :, :1],
                "bs seqlen dim -> (bs seqlen) dim",
            )
            outputs["surface_query_wallshearstress"] = einops.rearrange(
                x_surface_query[:, :, 1:],
                "bs seqlen dim -> (bs seqlen) dim",
            )

        # volume
        x = x_volume
        for block in self.volume_blocks:
            x = self._apply_block(block, x, attn_kwargs=dict(**volume_decoder_attn_kwargs))
        x = self.volume_decoder(x)
        # convert to sparse tensor
        if volume_query_position is None:
            # anchors only
            outputs["volume_anchor_pressure"] = einops.rearrange(x[:, :, :1], "bs seqlen dim -> (bs seqlen) dim")
            outputs["volume_anchor_velocity"] = einops.rearrange(x[:, :, 1:3], "bs seqlen dim -> (bs seqlen) dim")
            outputs["volume_anchor_vorticity"] = einops.rearrange(x[:, :, 3:4], "bs seqlen dim -> (bs seqlen) dim")
        else:
            # queries + anchors
            x1 = x[:, :num_volume_anchor_positions]
            x2 = x[:, num_volume_anchor_positions:]
            outputs["volume_anchor_pressure"] = einops.rearrange(x1[:, :, :1], "bs seqlen dim -> (bs seqlen) dim")
            outputs["volume_anchor_velocity"] = einops.rearrange(x1[:, :, 1:3], "bs seqlen dim -> (bs seqlen) dim")
            outputs["volume_anchor_vorticity"] = einops.rearrange(x1[:, :, 3:4], "bs seqlen dim -> (bs seqlen) dim")
            outputs["volume_query_pressure"] = einops.rearrange(x2[:, :, :1], "bs seqlen dim -> (bs seqlen) dim")
            outputs["volume_query_velocity"] = einops.rearrange(x2[:, :, 1:3], "bs seqlen dim -> (bs seqlen) dim")
            outputs["volume_query_vorticity"] = einops.rearrange(x2[:, :, 3:4], "bs seqlen dim -> (bs seqlen) dim")

        return outputs


def main():
    torch.manual_seed(0)
    num_geometry_positions = 655
    num_geometry_supernodes = 123
    num_surface_anchors = 234
    num_volume_anchors = 280
    num_surface_queries = 301
    num_volume_queries = 321
    data = {
        "geometry_position": torch.rand(num_geometry_positions, 2) * 1000,
        "geometry_supernode_idx": torch.randperm(num_geometry_positions)[:num_geometry_supernodes],
        "geometry_batch_idx": None,
        "flow_condition": torch.rand(1, 5),
        # anchors
        "surface_anchor_position": torch.rand(1, num_surface_anchors, 2) * 1000,
        "volume_anchor_position": torch.rand(1, num_volume_anchors, 2) * 1000,
        # queries
        "surface_query_position": torch.rand(1, num_surface_queries, 2) * 1000,
        "volume_query_position": torch.rand(1, num_volume_queries, 2) * 1000,
    }
    model = AnchoredBranchedUPT()
    outputs = model(**data)
    for key, value in outputs.items():
        print(f"{key}: {value.shape}")


if __name__ == "__main__":
    main()
