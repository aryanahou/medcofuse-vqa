"""MedCoFuse-VQA network, copied from the v3/v4 notebooks (cell "8) MedCoFuse-VQA v3 modules").

Module and parameter names are unchanged, so the notebooks' checkpoints load as they are. Differences from the
notebook, all inference-only:
  * the backbone and BERT are built without downloading ImageNet / BERT weights (the checkpoint overwrites them);
  * `encode_image` is split into `backbone_features` + `encode_features`, so the app can cache the expensive
    backbone pass per image and compute Grad-CAM on the feature maps;
  * `forward_from_features` runs the rest of the network for several questions about one image.
"""
import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH_FIELDS = ("d_model", "n_heads", "n_latents", "n_resampler_layers", "n_fusion_layers", "dropout", "multi_scale",
               "drop_path", "text_encoder")


def fp32_region(device_type):
    """Switch autocast off for the numerically sensitive answer head (as in the notebook)."""
    return torch.autocast(device_type, enabled=False)


def sincos_2d(h, w, d, device):
    """Fixed 2-D sine-cosine position embedding, shape (h*w, d)."""
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                          torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    omega = 1.0 / (10000 ** (torch.arange(d // 4, device=device, dtype=torch.float32) / (d // 4)))
    x, y = x.reshape(-1, 1) * omega, y.reshape(-1, 1) * omega
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], 1)


class FeedForward(nn.Module):
    def __init__(self, d, drop, mult=4):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.net = nn.Sequential(nn.Linear(d, d * mult), nn.GELU(), nn.Dropout(drop), nn.Linear(d * mult, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return x + self.drop(self.net(self.ln(x)))


class AttnBlock(nn.Module):
    """Pre-LN residual (self- or cross-) attention with an optional learned tanh gate."""
    def __init__(self, d, h, drop, gated=False, gate_init=0.5, cross=True):
        super().__init__()
        self.ln_q, self.ln_kv = nn.LayerNorm(d), (nn.LayerNorm(d) if cross else None)
        self.attn = nn.MultiheadAttention(d, h, dropout=drop, batch_first=True)
        self.gate = nn.Parameter(torch.tensor(gate_init)) if gated else None
        self.drop = nn.Dropout(drop)

    def forward(self, x, ctx=None, ctx_pad=None, need_weights=False):
        q = self.ln_q(x)
        kv = q if ctx is None else self.ln_kv(ctx)
        out, w = self.attn(q, kv, kv, key_padding_mask=ctx_pad, need_weights=need_weights)
        if self.gate is not None:
            out = torch.tanh(self.gate) * out
        return x + self.drop(out), w


class ScaleRoutedCross(nn.Module):
    """Latents read every feature scale with its own cross-attention; a per-question gate mixes the results."""
    def __init__(self, d, h, n_scales, drop):
        super().__init__()
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_scales)])
        self.attn = nn.ModuleList([nn.MultiheadAttention(d, h, dropout=drop, batch_first=True) for _ in range(n_scales)])
        self.drop = nn.Dropout(drop)

    def forward(self, x, scales, gate, need_weights=False):
        q = self.ln_q(x)
        out, ws = 0, []
        for s, tok in enumerate(scales):
            kv = self.ln_kv[s](tok)
            o, w = self.attn[s](q, kv, kv, need_weights=need_weights)
            out = out + gate[:, s, None, None] * o
            ws.append(w)
        return x + self.drop(out), ws


class QuestionRoutedResampler(nn.Module):
    """K learned latents, FiLM-conditioned on the question, read the image at several scales. The question decides
    how much each scale contributes (gate = softmax over scales)."""
    def __init__(self, d, h, n_latents, n_layers, n_scales, drop):
        super().__init__()
        self.n_scales = n_scales
        self.latents = nn.Parameter(torch.randn(n_latents, d) * 0.02)
        self.film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.scale_gate = nn.Linear(d, n_scales)
        nn.init.zeros_(self.scale_gate.weight); nn.init.zeros_(self.scale_gate.bias)
        self.layers = nn.ModuleList([nn.ModuleList([ScaleRoutedCross(d, h, n_scales, drop), AttnBlock(d, h, drop, cross=False),
                                                    FeedForward(d, drop)])
                                     for _ in range(n_layers)])

    def forward(self, scales, q_vec, need_weights=False):
        gamma, beta = self.film(q_vec).chunk(2, dim=-1)
        x = self.latents.unsqueeze(0) * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        gate = self.scale_gate(q_vec).float().softmax(-1)                     # (B, n_scales)
        ws = None
        for cross, self_attn, ff in self.layers:
            x, ws = cross(x, scales, gate, need_weights=need_weights)
            x, _ = self_attn(x)
            x = ff(x)
        return x, gate, ws                                                    # ws: last layer, one (B, K, N_s) per scale


class CoAttentionLayer(nn.Module):
    """Question tokens and visual latents update each other (bidirectional, gated)."""
    def __init__(self, d, h, drop):
        super().__init__()
        self.t_self, self.v_self = AttnBlock(d, h, drop, cross=False), AttnBlock(d, h, drop, cross=False)
        self.t_cross, self.v_cross = AttnBlock(d, h, drop, gated=True), AttnBlock(d, h, drop, gated=True)
        self.t_ff, self.v_ff = FeedForward(d, drop), FeedForward(d, drop)

    def forward(self, t, v, t_pad):
        t, _ = self.t_self(t, ctx_pad=t_pad)
        v, _ = self.v_self(v)
        t_new, _ = self.t_cross(t, v)                  # text  <- vision
        v_new, _ = self.v_cross(v, t, ctx_pad=t_pad)   # vision <- text
        return self.t_ff(t_new), self.v_ff(v_new)


def make_backbone(name, drop_path):
    """The notebook's make_backbone without the ImageNet download (the checkpoint holds the fine-tuned weights)."""
    import timm
    from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    m = timm.create_model(name, pretrained=False, features_only=True, drop_path_rate=drop_path)
    pc = getattr(m, "pretrained_cfg", None) or {}
    mean, std = tuple(pc.get("mean", IMAGENET_DEFAULT_MEAN)), tuple(pc.get("std", IMAGENET_DEFAULT_STD))
    return m, mean, std, list(m.feature_info.channels()), list(m.feature_info.reduction())


class MedCoFuseV3(nn.Module):
    """Same parameters as the notebook's MedCoFuseV3 (v3 and v4 checkpoints both load)."""

    def __init__(self, backbone_name, n_answers, n_datasets, cfg, text_config):
        super().__init__()
        from transformers import AutoModel
        cfg = cfg if isinstance(cfg, SimpleNamespace) else SimpleNamespace(**cfg)
        d, h, drop = cfg.d_model, cfg.n_heads, cfg.dropout
        self.backbone, mean, std, ch, red = make_backbone(backbone_name, cfg.drop_path)
        self.register_buffer("px_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("px_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.n_scales = 2 if cfg.multi_scale else 1
        self.scale_ch = ch[-self.n_scales:]
        self.v_proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(c), nn.Linear(c, d)) for c in self.scale_ch])
        self.scale_emb = nn.Parameter(torch.zeros(self.n_scales, d))
        self.img_proj = nn.Sequential(nn.LayerNorm(ch[-1]), nn.Linear(ch[-1], d))
        self.text = AutoModel.from_config(text_config).float()
        if getattr(self.text, "pooler", None) is not None:
            self.text.pooler = None                    # unused: we read the token states
        dt = self.text.config.hidden_size
        self.t_proj = nn.Sequential(nn.LayerNorm(dt), nn.Linear(dt, d))
        self.ds_tok = nn.Embedding(n_datasets, d)
        self.modality = nn.Parameter(torch.zeros(2, d))
        self.resampler = QuestionRoutedResampler(d, h, cfg.n_latents, cfg.n_resampler_layers, self.n_scales, drop)
        self.fusion = nn.ModuleList([CoAttentionLayer(d, h, drop) for _ in range(cfg.n_fusion_layers)])
        self.t_ln, self.v_ln = nn.LayerNorm(d), nn.LayerNorm(d)
        self.pool = nn.MultiheadAttention(d, h, dropout=drop, batch_first=True)   # question-attended pooling
        self.fuse = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d), nn.LayerNorm(d))
        self.type_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        # answer anchors: MLP(BERT embedding of the answer text) + free residual, compared by cosine.
        # ans_sem is a buffer saved in every checkpoint, so it starts as zeros here.
        self.register_buffer("ans_sem", torch.zeros(n_answers, dt))
        self.ans_proj = nn.Sequential(nn.Linear(dt, d), nn.GELU(), nn.Linear(d, d))
        self.ans_free = nn.Parameter(torch.zeros(n_answers, d))
        self.ans_bias = nn.Parameter(torch.zeros(n_answers))
        self.q_out = nn.Linear(d, d)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    # --- image -------------------------------------------------------------------------------------------------
    def backbone_features(self, pixels):
        """pixels in [0, 1], (B, 3, S, S) -> the last n_scales feature maps of the backbone (the expensive part)."""
        x = ((pixels - self.px_mean) / self.px_std).contiguous(memory_format=torch.channels_last)
        return list(self.backbone(x))[-self.n_scales:]

    def encode_features(self, feats):
        """The rest of the notebook's encode_image, from the last n_scales feature maps."""
        toks, grids = [], []
        for s, f in enumerate(feats):
            c = self.scale_ch[s]
            if f.shape[1] != c and f.shape[-1] == c:   # channels-last feature map -> NCHW
                f = f.permute(0, 3, 1, 2)
            B, C, H, W = f.shape
            t = self.v_proj[s](f.flatten(2).transpose(1, 2))
            t = t + (sincos_2d(H, W, t.shape[-1], t.device) + self.scale_emb[s] + self.modality[0]).to(t.dtype)
            toks.append(t)
            grids.append((H, W))
        g = feats[-1]
        g = g.mean((1, 2)) if (g.shape[1] != self.scale_ch[-1] and g.shape[-1] == self.scale_ch[-1]) else g.mean((2, 3))
        return toks, self.img_proj(g), grids

    def encode_image(self, pixels):
        return self.encode_features(self.backbone_features(pixels))

    # --- question ----------------------------------------------------------------------------------------------
    def encode_question(self, q_ids, q_mask, ds):
        L = int(q_mask.sum(1).max())
        ids, am = q_ids[:, :L], q_mask[:, :L]
        t = self.text(input_ids=ids, attention_mask=am).last_hidden_state
        t = self.t_proj(t) + self.modality[1]
        t = torch.cat([self.ds_tok(ds).unsqueeze(1).to(t.dtype), t], 1)          # position 0: dataset token = [CLS]
        pad = torch.cat([torch.zeros_like(am[:, :1], dtype=torch.bool), am == 0], 1)
        return t, pad

    # --- fusion + answer -----------------------------------------------------------------------------------------
    def answer_head(self, toks, g_img, t, pad, q0, slot, explain=False):
        """Resampler -> co-attention -> pooling -> answer anchors, for questions t about images `slot`."""
        v, gate, ws = self.resampler([tk[slot] for tk in toks], q0, need_weights=explain)
        for layer in self.fusion:
            t, v = layer(t, v, pad)
        t, v = self.t_ln(t), self.v_ln(v)
        q = t[:, 0]
        v_pool, pool_w = self.pool(q.unsqueeze(1), v, v, need_weights=explain)
        v_pool = v_pool.squeeze(1)
        hfused = self.fuse(torch.cat([q, v_pool, q * v_pool, g_img[slot]], dim=-1))
        with fp32_region(hfused.device.type):
            hf = hfused.float()
            z = F.normalize(self.q_out(hf), dim=-1)
            anchors = F.normalize(self.ans_proj(self.ans_sem) + self.ans_free, dim=-1)
            scale = self.logit_scale.exp().clamp(max=50)
            logits = scale * z @ anchors.t() + self.ans_bias
            type_logit = self.type_head(hf).squeeze(-1)
        return dict(logits=logits, type_logit=type_logit, scale=scale, gate=gate), pool_w, ws

    @staticmethod
    def relevance(gate, pool_w, ws, grids):
        """Question-conditioned relevance of each image location on the fine grid (the notebook's explain=True):
        pooling attention over latents x the latents' attention over image tokens, mixed by the scale gate."""
        H0, W0 = grids[0]
        rel = 0
        for s, (w_s, (H, W)) in enumerate(zip(ws, grids)):
            r = (pool_w @ w_s).squeeze(1).float().view(-1, 1, H, W)
            if (H, W) != (H0, W0):
                r = F.interpolate(r, size=(H0, W0), mode="bilinear", align_corners=False)
            rel = rel + gate[:, s, None, None, None] * r
        return rel.flatten(1)

    def forward_from_features(self, feats, q_ids, q_mask, ds, explain=False):
        """All questions (q_ids: (B, L)) are about the single image whose backbone features are `feats` (batch 1)."""
        toks, g_img, grids = self.encode_features(feats)
        t, pad = self.encode_question(q_ids, q_mask, ds)
        valid = (~pad).unsqueeze(-1).to(t.dtype)
        q0 = (t * valid).sum(1) / valid.sum(1)
        slot = torch.zeros(q_ids.shape[0], dtype=torch.long, device=q_ids.device)
        out, pool_w, ws = self.answer_head(toks, g_img, t, pad, q0, slot, explain)
        out["grids"] = grids
        if explain:
            out["patch_relevance"] = self.relevance(out["gate"], pool_w, ws, grids)
        return out

    def forward(self, pixels, img_slot, q_ids, q_mask, ds, explain=False):
        """The notebook's forward (several images per batch), kept for compatibility."""
        toks, g_img, grids = self.encode_image(pixels)
        t, pad = self.encode_question(q_ids, q_mask, ds)
        valid = (~pad).unsqueeze(-1).to(t.dtype)
        q0 = (t * valid).sum(1) / valid.sum(1)
        out, pool_w, ws = self.answer_head(toks, g_img, t, pad, q0, img_slot, explain)
        if explain:
            out["patch_relevance"] = self.relevance(out["gate"], pool_w, ws, grids)
        return out
