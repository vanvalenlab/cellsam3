"""P5 lineage models: the base event scorer and the visual Track-Event DAG scorer (eval paths only).

Port of the reference (training repo `4b413174`):

- `EventScorer`: `linmodel.py` 57-100 (the base scorer of each bundle member).
- `VisDAGModelV4` <- `VisDAGModel` <- `EventDAGModelV2` <- `EventDAGModel`, with `GroupFPNStem`,
  `_ResGNBlock`, `_init_small_proj`, `MergeHead`, `SymmetricKymoEncoder`: `l137_p4_train.py`
  88-271, `l136_vis_train.py` 85-251, `l135_train.py` 114-120, `dag_model.py` 22-202.

The module attribute names are those of the reference, so the `state_dict` keys of a real bundle
load strictly. The constructors consume the torch RNG in the same order as the reference (the
weights are then overwritten by the bundle). Only `VisDAGModelV4.forward` is ported: the parent
classes' `forward` methods are never reached through it. The training-only branches
(`self.training and ...`: source dropout, D4 augmentation) are dropped; in eval they are false.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

NULL, DIV, MISS, AMBIG = 0, 1, 2, 3

IMG_OUT = 48
MASK_OUT = 24
VIS_CH = 64


# ---------------------------------------------------------------------------------------------- dag_model


def _mlp(d_in: int, w: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, w), nn.GELU(), nn.Linear(w, w))


def _positions(grp: torch.Tensor, n_groups: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Within-group rank (`0..count[g]-1`) and per-group counts (`dag_model._positions`)."""
    if grp.numel() == 0:
        return torch.zeros(0, dtype=torch.int64, device=grp.device), torch.zeros(
            n_groups, dtype=torch.int64, device=grp.device
        )
    if not bool((grp[1:] >= grp[:-1]).all()):
        order = torch.argsort(grp, stable=True)
    else:
        order = None
    counts = torch.bincount(grp, minlength=n_groups)
    offsets = torch.cumsum(counts, 0) - counts
    if order is None:
        pos = torch.arange(grp.numel(), device=grp.device) - offsets[grp]
    else:
        pos = torch.empty_like(grp)
        sorted_g = grp[order]
        pos[order] = torch.arange(grp.numel(), device=grp.device) - offsets[sorted_g]
    return pos, counts


def swap_kymo_uint8(k: torch.Tensor) -> torch.Tensor:
    """Exact `(c1, c2) <-> (c2, c1)` involution on `(N, 3, 5, 32)` uint8 kymographs."""
    if k.numel() == 0:
        return k
    c0 = torch.flip(k[:, 0], dims=[-1])
    c1 = torch.flip(k[:, 1], dims=[-1])
    c2 = 254 - torch.flip(k[:, 2], dims=[-1])
    return torch.stack([c0, c1, c2], dim=1)


def _norm_kymo(k: torch.Tensor) -> torch.Tensor:
    kf = k.to(torch.float32)
    c0 = kf[:, 0] / 254.0
    c1 = kf[:, 1] / 254.0
    c2 = (kf[:, 2] - 127.0) / 127.0
    return torch.stack([c0, c1, c2], dim=1)


class SymmetricKymoEncoder(nn.Module):
    """Swap-invariant 2D CNN over `(N, 3, 5, 32)` axial kymographs."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.out_dim = out_dim
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=(3, 5), padding=(1, 2)),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=(3, 5), stride=(1, 2), padding=(1, 2)),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 * 3, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def _encode_one(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        g_mean = h.mean(dim=(-2, -1))
        g_max = h.amax(dim=(-2, -1))
        t_mid = h[:, :, 2, :].mean(dim=-1)
        return self.proj(torch.cat([g_mean, g_max, t_mid], dim=-1))

    def forward(self, k_uint8: torch.Tensor) -> torch.Tensor:
        if k_uint8.shape[0] == 0:
            return k_uint8.new_zeros((0, self.out_dim), dtype=torch.float32)
        x1 = _norm_kymo(k_uint8)
        x2 = _norm_kymo(swap_kymo_uint8(k_uint8))
        return 0.5 * (self._encode_one(x1) + self._encode_one(x2))


class MergeHead(nn.Module):
    """`2->1` merge candidates -> `(false_merge, multicell_merge, absorb_merge)` logits."""

    def __init__(self, d_merge: int = 14, width: int = 128):
        super().__init__()
        self.feat = _mlp(d_merge, width)
        self.kymo = SymmetricKymoEncoder(width)
        self.src = None
        self.out = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width // 2),
            nn.GELU(),
            nn.Linear(width // 2, 3),
        )

    def attach_sources(self, n_sources: int, width: int) -> None:
        if n_sources > 0:
            self.src = nn.Embedding(int(n_sources), width)
            nn.init.zeros_(self.src.weight)

    def forward(
        self,
        merge_x: torch.Tensor,
        merge_kymo: torch.Tensor,
        source_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M = merge_x.shape[0]
        if M == 0:
            return merge_x.new_zeros((0, 3), dtype=torch.float32)
        h = self.feat(merge_x) + self.kymo(merge_kymo)
        if source_idx is not None and self.src is not None:
            known = (source_idx >= 0).to(h.dtype).unsqueeze(-1)
            h = h + self.src(source_idx.clamp(min=0)) * known
        return self.out(h)


class EventDAGModel(nn.Module):
    """Parameters of the joint `[NULL, SPLIT, CLUMP]` group scorer + `MERGE` head (`dag_model.py:142-202`)."""

    def __init__(
        self,
        d_mother: int = 14,
        d_mother_dag: int = 8,
        d_opt: int = 20,
        d_pair: int = 5,
        d_pair_dag: int = 14,
        d_clump: int = 10,
        d_merge: int = 14,
        width: int = 128,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        max_tokens: int = 96,
        n_sources: int = 0,
        use_base_residual: bool = True,
    ):
        super().__init__()
        self.width = width
        self.max_tokens = max_tokens
        self.use_base_residual = use_base_residual

        self.mother = _mlp(d_mother + d_mother_dag, width)
        self.opt = _mlp(d_opt, width)
        self.pair = _mlp(d_pair + d_pair_dag + 2, width)
        self.pair_kymo = SymmetricKymoEncoder(width)

        self.clump = _mlp(d_clump + d_merge, width)
        self.clump_in_kymo = SymmetricKymoEncoder(width)

        self.tok = _mlp(width, width)
        self.null_vec = nn.Parameter(torch.zeros(width))
        self.type_emb = nn.Embedding(3, width)
        nn.init.normal_(self.type_emb.weight, mean=0.0, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=2 * width,
            dropout=dropout,
            batch_first=True,
        )
        self.enc = nn.TransformerEncoder(
            enc_layer, num_layers=layers, enable_nested_tensor=False
        )

        self.head_site = nn.Linear(width, 1)
        self.head_clump = nn.Linear(width, 1)
        nn.init.normal_(self.head_site.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head_site.bias)
        nn.init.normal_(self.head_clump.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.head_clump.bias, -1.5)

        self.base_scale = nn.Parameter(torch.tensor(1.0))

        self.merge_head = MergeHead(d_merge=d_merge, width=width)
        self.src = None
        if n_sources > 0:
            self.src = nn.Embedding(int(n_sources), width)
            nn.init.zeros_(self.src.weight)
            self.merge_head.attach_sources(n_sources, width)


class EventDAGModelV2(EventDAGModel):
    """`EventDAGModel` + subtype-gated base residual and `is_dfh` calibration (`l135_train.py:114-120`)."""

    def __init__(self, *args, source_dropout: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.source_dropout = float(source_dropout)
        self.base_scale_extra = nn.Parameter(torch.tensor(0.35))
        self.obj_dfh_emb = nn.Embedding(2, self.width)
        nn.init.zeros_(self.obj_dfh_emb.weight)
        self.dfh_pair_bias = nn.Parameter(torch.tensor(0.0))


# ---------------------------------------------------------------------------------------------- l136_vis_train


class _ResGNBlock(nn.Module):
    """GroupNorm residual 2D conv block."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.gn1 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(
            c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.gn2 = nn.GroupNorm(8, c_out)
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(8, c_out),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class GroupFPNStem(nn.Module):
    """`group_img (G, 5, 48, 48)` uint8 -> `(v_mother (G, 64), F_map (G, 64, 24, 24))`."""

    def __init__(self, in_ch: int = 5, vis_ch: int = VIS_CH):
        super().__init__()
        self.vis_ch = int(vis_ch)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.stage24 = _ResGNBlock(32, vis_ch, stride=2)
        self.stage12 = _ResGNBlock(vis_ch, vis_ch * 2, stride=2)
        self.stage12b = _ResGNBlock(vis_ch * 2, vis_ch * 2, stride=1)

        self.lat12 = nn.Conv2d(vis_ch * 2, vis_ch, kernel_size=1, bias=False)
        self.fpn_out = nn.Sequential(
            nn.Conv2d(vis_ch, vis_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, vis_ch),
            nn.GELU(),
        )
        self.mother_head = nn.Sequential(
            nn.Linear(vis_ch * 2 + vis_ch, vis_ch),
            nn.LayerNorm(vis_ch),
            nn.GELU(),
        )

    def forward(self, group_img_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        G = group_img_u8.shape[0]
        if G == 0:
            z_m = group_img_u8.new_zeros((0, self.vis_ch), dtype=torch.float32)
            z_f = group_img_u8.new_zeros(
                (0, self.vis_ch, MASK_OUT, MASK_OUT), dtype=torch.float32
            )
            return z_m, z_f

        x = group_img_u8.to(torch.float32) / 255.0
        x = torch.cat([x[:, :4] - 0.5, x[:, 4:5]], dim=1)

        h0 = self.stem(x)
        h24 = self.stage24(h0)
        h12 = self.stage12b(self.stage12(h24))
        up24 = F.interpolate(self.lat12(h12), size=(MASK_OUT, MASK_OUT), mode="nearest")
        fmap = self.fpn_out(h24 + up24)

        m_mask24 = F.avg_pool2d(
            group_img_u8[:, 4:5].to(torch.float32) / 255.0, kernel_size=2, stride=2
        )
        m_w = m_mask24.flatten(1)
        m_w = m_w / (m_w.sum(dim=-1, keepdim=True) + 1e-4)
        m_pool = torch.einsum("g c s, g s -> g c", fmap.flatten(2), m_w)
        g_avg = h12.mean(dim=(-2, -1))
        v_mother = self.mother_head(torch.cat([g_avg, m_pool], dim=-1))
        return v_mother, fmap


def _init_small_proj(in_dim: int, out_dim: int) -> nn.Sequential:
    lin1 = nn.Linear(in_dim, out_dim)
    lin2 = nn.Linear(out_dim, out_dim)
    nn.init.normal_(lin2.weight, mean=0.0, std=0.01)
    nn.init.zeros_(lin2.bias)
    return nn.Sequential(nn.LayerNorm(in_dim), lin1, nn.GELU(), lin2)


class VisDAGModel(EventDAGModelV2):
    """`EventDAGModelV2` + the 2D group / option / bridge visual encoders (`l136_vis_train.py:175-251`)."""

    def __init__(self, *args, use_d4_aug: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_d4_aug = bool(use_d4_aug)
        self.vis_stem = GroupFPNStem(in_ch=5, vis_ch=VIS_CH)
        self.vis_mother_proj = _init_small_proj(VIS_CH, self.width)
        self.vis_opt_proj = _init_small_proj(VIS_CH * 2 + 2, self.width)
        self.vis_pair_proj = _init_small_proj(VIS_CH * 3 + 1, self.width)
        self.vis_opt_low = nn.Linear(VIS_CH * 2 + 2, VIS_CH)

    def _pool_options_and_pairs(
        self,
        fmap: torch.Tensor,
        opt_mask_u8: torch.Tensor,
        opt_group: torch.Tensor,
        pair_idx: torch.Tensor,
        pair_group: torch.Tensor,
        pair_subchunk: int = 2048,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        O_n = opt_mask_u8.shape[0]
        P_n = pair_idx.shape[0]
        if O_n == 0:
            return fmap.new_zeros((0, self.width)), fmap.new_zeros((0, self.width))

        f_flat = fmap.flatten(2)
        om = opt_mask_u8.to(torch.float32) / 255.0
        m_t = om[:, 0].flatten(1)
        m_t1 = om[:, 1].flatten(1)
        mass_t = m_t.mean(dim=-1, keepdim=True)
        mass_t1 = m_t1.mean(dim=-1, keepdim=True)

        w_t = m_t / (m_t.sum(dim=-1, keepdim=True) + 1e-4)
        w_t1 = m_t1 / (m_t1.sum(dim=-1, keepdim=True) + 1e-4)

        pool_t = fmap.new_empty((O_n, VIS_CH))
        pool_t1 = fmap.new_empty((O_n, VIS_CH))
        for o0 in range(0, O_n, pair_subchunk):
            o1 = min(O_n, o0 + pair_subchunk)
            fg_o = f_flat[opt_group[o0:o1]]
            pool_t[o0:o1] = torch.einsum("q c s, q s -> q c", fg_o, w_t[o0:o1])
            pool_t1[o0:o1] = torch.einsum("q c s, q s -> q c", fg_o, w_t1[o0:o1])

        raw_opt = torch.cat([pool_t, pool_t1, mass_t, mass_t1], dim=-1)
        h_vis_opt = self.vis_opt_proj(raw_opt)
        if P_n == 0:
            return h_vis_opt, fmap.new_zeros((0, self.width))

        v_low = F.gelu(self.vis_opt_low(raw_opt))
        dil = (
            (F.avg_pool2d(om[:, 0:1], kernel_size=3, stride=1, padding=1) * 3.0)
            .clamp(0.0, 1.0)
            .flatten(1)
        )

        v_bridge = fmap.new_empty((P_n, VIS_CH))
        b_mass = fmap.new_empty((P_n, 1))
        for p0 in range(0, P_n, pair_subchunk):
            p1 = min(P_n, p0 + pair_subchunk)
            i1 = pair_idx[p0:p1, 0]
            i2 = pair_idx[p0:p1, 1]
            pg = pair_group[p0:p1]
            bij = dil[i1] * dil[i2]
            b_mass[p0:p1] = bij.mean(dim=-1, keepdim=True)
            wb = bij / (bij.sum(dim=-1, keepdim=True) + 1e-4)
            fg_p = f_flat[pg]
            v_bridge[p0:p1] = torch.einsum("q c s, q s -> q c", fg_p, wb)

        i1_all = pair_idx[:, 0]
        i2_all = pair_idx[:, 1]
        v_sum = v_low[i1_all] + v_low[i2_all]
        v_diff = (v_low[i1_all] - v_low[i2_all]).abs()
        h_vis_pair = self.vis_pair_proj(
            torch.cat([v_bridge, v_sum, v_diff, b_mass], dim=-1)
        )
        return h_vis_opt, h_vis_pair


# ---------------------------------------------------------------------------------------------- l137_p4_train


class VisDAGModelV4(VisDAGModel):
    """`VisDAGModel` + per-source pair calibration `src_pair_bias` (`l137_p4_train.py:84-250`)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n_s = max(int(kwargs.get("n_sources", 4)), 1)
        self.src_pair_bias = nn.Parameter(torch.zeros(n_s))

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        mother_x = batch["mother_x"]
        mother_dag_x = batch["mother_dag_x"]
        opt_x = batch["opt_x"]
        pair_idx = batch["pair_idx"]
        pair_group = batch["pair_group"]
        pair_x = batch["pair_x"]
        pair_dag_x = batch["pair_dag_x"]
        pair_kymo = batch["pair_kymo"]
        clump_meta = batch["clump_meta"]
        clump_x = batch["clump_x"]
        clump_in_merge_x = batch["clump_in_merge_x"]
        clump_in_kymo = batch["clump_in_kymo"]

        G = mother_x.shape[0]
        P = pair_x.shape[0]
        C_n = clump_x.shape[0]
        dev = mother_x.device

        if "merge_x" in batch:
            m_src = batch.get("merge_source_idx")
            merge_logit = self.merge_head(batch["merge_x"], batch["merge_kymo"], m_src)
        else:
            merge_logit = mother_x.new_zeros((0, 3))

        if G == 0:
            return {
                "null_logit": mother_x.new_zeros((0,)),
                "pair_logit": mother_x.new_zeros((0,)),
                "clump_logit": mother_x.new_zeros((0,)),
                "merge_logit": merge_logit,
            }

        base_nl = batch.get("base_null_logit")
        base_pl = batch.get("base_pair_logit")
        if base_nl is None or not self.use_base_residual:
            base_nl = mother_x.new_zeros((G,))
        if base_pl is None or not self.use_base_residual:
            base_pl = mother_x.new_zeros((P,))

        group_img = batch["group_img"]
        opt_mask = batch["opt_mask"]
        opt_group = batch["opt_group"]

        v_mother, fmap = self.vis_stem(group_img)
        h_vis_opt, h_vis_pair = self._pool_options_and_pairs(
            fmap, opt_mask, opt_group, pair_idx, pair_group
        )

        hm = self.mother(
            torch.cat([mother_x, mother_dag_x], dim=-1)
        ) + self.vis_mother_proj(v_mother)
        group_is_dfh = batch.get("group_is_dfh")
        if group_is_dfh is not None:
            hm = hm + self.obj_dfh_emb(group_is_dfh.clamp(0, 1))

        source_idx = batch.get("source_idx")
        s_use_group = None
        if source_idx is not None and self.src is not None:
            s_use_group = source_idx
            known = (s_use_group >= 0).to(hm.dtype).unsqueeze(-1)
            hm = hm + self.src(s_use_group.clamp(min=0)) * known

        t_emb = self.type_emb.weight
        hn = self.tok(self.null_vec.expand(G, -1) + hm + t_emb[0])

        if P > 0:
            ho = self.opt(opt_x) + h_vis_opt
            margin = (base_pl - base_nl[pair_group]).clamp(-15.0, 15.0) / 5.0
            p_in = torch.cat(
                [pair_x, pair_dag_x, margin.unsqueeze(-1), margin.abs().unsqueeze(-1)],
                dim=-1,
            )
            hp_raw = (
                ho[pair_idx[:, 0]]
                + ho[pair_idx[:, 1]]
                + self.pair(p_in)
                + self.pair_kymo(pair_kymo)
                + h_vis_pair
                + hm[pair_group]
            )
            hp = self.tok(hp_raw + t_emb[1])
        else:
            hp_raw = mother_x.new_zeros((0, self.width))
            hp = mother_x.new_zeros((0, self.width))

        if C_n > 0:
            c_grp = clump_meta[:, 0]
            c_pout = clump_meta[:, 1]
            hc_raw = (
                hp_raw[c_pout]
                + self.clump(torch.cat([clump_x, clump_in_merge_x], dim=-1))
                + self.clump_in_kymo(clump_in_kymo)
            )
            hc = self.tok(hc_raw + t_emb[2])
        else:
            c_grp = torch.zeros(0, dtype=torch.int64, device=dev)
            hc = mother_x.new_zeros((0, self.width))

        p_pos, p_cnt = _positions(pair_group, G)
        c_pos, c_cnt = _positions(c_grp, G)
        tot_cnt = 1 + p_cnt + c_cnt
        max_w = int(tot_cnt.max().item()) if tot_cnt.numel() else 1
        if max_w > self.max_tokens:
            raise ValueError(
                f"group token count {max_w} > max_tokens={self.max_tokens}"
            )

        tokens = hm.new_zeros((G, max_w, self.width))
        tokens[:, 0] = hn.to(tokens.dtype)
        if P > 0:
            tokens[pair_group, 1 + p_pos] = hp.to(tokens.dtype)
        if C_n > 0:
            c_slot = 1 + p_cnt[c_grp] + c_pos
            tokens[c_grp, c_slot] = hc.to(tokens.dtype)

        pad = torch.arange(max_w, device=dev)[None, :] >= tot_cnt[:, None]
        enc_out = self.enc(tokens, src_key_padding_mask=pad)

        res_nl = self.head_site(enc_out[:, 0]).squeeze(-1)
        null_logit = self.base_scale * base_nl + res_nl

        if P > 0:
            res_pl = self.head_site(enc_out[pair_group, 1 + p_pos]).squeeze(-1)
            pair_is_base = batch.get("pair_is_base")
            if pair_is_base is not None:
                scale_p = torch.where(
                    pair_is_base, self.base_scale, self.base_scale_extra
                )
            else:
                scale_p = self.base_scale
            dfh_shift = (
                self.dfh_pair_bias * group_is_dfh[pair_group].to(res_pl.dtype)
                if group_is_dfh is not None
                else 0.0
            )
            src_shift = 0.0
            if s_use_group is not None:
                sg_p = s_use_group[pair_group]
                known_p = (sg_p >= 0).to(res_pl.dtype)
                src_shift = self.src_pair_bias[sg_p.clamp(min=0)] * known_p
            pair_logit = scale_p * base_pl + res_pl + dfh_shift + src_shift
        else:
            pair_logit = mother_x.new_zeros((0,))

        if C_n > 0:
            c_slot = 1 + p_cnt[c_grp] + c_pos
            clump_logit = null_logit[c_grp] + self.head_clump(
                enc_out[c_grp, c_slot]
            ).squeeze(-1)
        else:
            clump_logit = mother_x.new_zeros((0,))

        return {
            "null_logit": null_logit,
            "pair_logit": pair_logit,
            "clump_logit": clump_logit,
            "merge_logit": merge_logit,
        }


def build_vis_dag_model_v4(
    n_sources: int, source_dropout: float = 0.5, use_d4_aug: bool = True
) -> VisDAGModelV4:
    """The bundle's DAG model shape (`l137_p4_train.build_vis_dag_model_v4`)."""
    return VisDAGModelV4(
        d_mother=14,
        d_mother_dag=8,
        d_opt=20,
        d_pair=5,
        d_pair_dag=14,
        d_clump=10,
        d_merge=14,
        width=128,
        layers=2,
        heads=4,
        dropout=0.1,
        max_tokens=96,
        n_sources=n_sources,
        use_base_residual=True,
        source_dropout=source_dropout,
        use_d4_aug=use_d4_aug,
    )


def load_dag_state(model: VisDAGModelV4, state_dict: dict) -> None:
    """Load a `vis_v4` state (exact) or a `vis_v3` one (only `src_pair_bias` missing, kept zero).

    Port of `l137_p4_train._load_p4_ckpt_state`; raises on any other mismatch."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected or (missing and set(missing) != {"src_pair_bias"}):
        raise RuntimeError(
            f"checkpoint state mismatch: missing={missing}, unexpected={unexpected}"
        )


# ---------------------------------------------------------------------------------------------- linmodel


def _positions_sorted(pair_group: torch.Tensor, n_groups: int):
    """Position of each pair inside its group (`linmodel._positions`)."""
    if pair_group.numel() and not bool((pair_group[1:] >= pair_group[:-1]).all()):
        order = torch.argsort(pair_group, stable=True)
    else:
        order = None
    counts = torch.bincount(pair_group, minlength=n_groups)
    offsets = torch.cumsum(counts, 0) - counts
    if order is None:
        pos = (
            torch.arange(pair_group.numel(), device=pair_group.device)
            - offsets[pair_group]
        )
    else:
        pos = torch.empty_like(pair_group)
        sorted_g = pair_group[order]
        pos[order] = (
            torch.arange(pair_group.numel(), device=pair_group.device)
            - offsets[sorted_g]
        )
    return pos, counts


class EventScorer(nn.Module):
    """The per-mother base event scorer (`linmodel.EventScorer`): `[NULL, pairs]` tokens per group."""

    def __init__(
        self,
        d_mother: int,
        d_opt: int,
        d_pair: int,
        width: int = 128,
        layers: int = 2,
        heads: int = 4,
        arch: str = "transformer",
        dropout: float = 0.1,
        max_tokens: int = 29,
        n_sources: int = 0,
    ):
        super().__init__()
        if arch not in ("transformer", "mlp"):
            raise ValueError(arch)
        self.arch, self.max_tokens = arch, max_tokens
        self.mother = _mlp(d_mother, width)
        self.opt = _mlp(d_opt, width)
        self.pair = _mlp(d_pair, width)
        self.tok = _mlp(width, width)
        self.null = nn.Parameter(torch.zeros(width))
        if arch == "transformer":
            layer = nn.TransformerEncoderLayer(
                width,
                heads,
                dim_feedforward=2 * width,
                dropout=dropout,
                batch_first=True,
            )
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(width, 1)
        self.src = None
        if n_sources > 0:
            self.src = nn.Embedding(int(n_sources), width)
            nn.init.zeros_(self.src.weight)

    def forward(self, mother_x, opt_x, pair_idx, pair_group, pair_x, source_idx=None):
        G = mother_x.shape[0]
        hm = self.mother(mother_x)
        if source_idx is not None and self.src is not None:
            known = (source_idx >= 0).to(hm.dtype).unsqueeze(-1)
            hm = hm + self.src(source_idx.clamp(min=0)) * known
        ho = self.opt(opt_x)
        hp = self.tok(
            ho[pair_idx[:, 0]] + ho[pair_idx[:, 1]] + self.pair(pair_x) + hm[pair_group]
        )
        hn = self.tok(self.null.expand(G, -1) + hm)
        pos, counts = _positions_sorted(pair_group, G)
        width = int(counts.max()) + 1 if counts.numel() else 1
        if width > self.max_tokens:
            raise ValueError(
                f"group with {width} tokens > max_tokens={self.max_tokens}"
            )
        if self.arch == "mlp":
            return self.head(hn).squeeze(-1), self.head(hp).squeeze(-1)
        tokens = hp.new_zeros(G, width, hp.shape[1])
        tokens[:, 0] = hn
        tokens[pair_group, 1 + pos] = hp
        pad = torch.arange(width, device=hp.device)[None, :] > counts[:, None]
        out = self.head(self.enc(tokens, src_key_padding_mask=pad)).squeeze(-1)
        return out[:, 0], out[pair_group, 1 + pos]
