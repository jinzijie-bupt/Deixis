from __future__ import annotations

import json, math
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

POINT_VERSION = 'point_module'
NEUTRAL_PROMPT = 'pick up the object and place it in the basket'
DEFAULTS = dict(
    point_module_mode='off',
    ptr_type='equiv',
    mr=1,
    lam_ptr=1.0,
    lam_mr=1.0,
    d_ptr=256,
    grid=14,
    sigma_cells=0.5,
    n_fourier=8,
    neutral_prompt=NEUTRAL_PROMPT,
    reg_tok=32,
    reg_hidden=512,
    head_init_seed=12345,
    version=POINT_VERSION,
    readout='peak',
    peak_radius=1,
)


def make_config(**kw):
    c = dict(DEFAULTS)
    for k, v in kw.items():
        if v is not None:
            c[k] = v
    assert c['point_module_mode'] in ('off', 'hard', 'soft', 'oracle'), c['point_module_mode']
    assert c['ptr_type'] in ('equiv', 'reg'), c['ptr_type']
    assert not (c['ptr_type'] == 'reg' and c['point_module_mode'] == 'oracle'), (
        'oracle uses the GT pointer; ptr_type irrelevant -> use equiv'
    )
    assert c['readout'] in ('peak', 'global'), c['readout']
    assert int(c['peak_radius']) >= 0, c['peak_radius']
    return c


def fourier(uv, n):
    f = (2.0 ** torch.arange(n, device=uv.device, dtype=uv.dtype)) * math.pi
    a = uv[..., None] * f
    return torch.cat([uv, a.sin().flatten(-2), a.cos().flatten(-2)], -1)


class PointHeads(nn.Module):
    def __init__(self, cfg, c3=1024, c4=2048, d_txt=1024, d_tok=1024, n_img_tok=49):
        super().__init__()
        d, cv = cfg['d_ptr'], c3 + c4
        self.v_norm = nn.LayerNorm(cv)
        self.t_score = nn.Linear(d_txt, 1)
        if cfg['ptr_type'] == 'equiv':
            self.v_mlp = nn.Sequential(nn.Linear(cv, 512), nn.GELU(), nn.Linear(512, d))
            self.t_mlp = nn.Sequential(nn.LayerNorm(d_txt), nn.Linear(d_txt, 512), nn.GELU(), nn.Linear(512, d))
            self.logit_scale = nn.Parameter(torch.full((1,), math.log(1.0 / math.sqrt(d)) + math.log(4.0)))
        self.z_tok = nn.Sequential(nn.Linear(cv, d_tok), nn.LayerNorm(d_tok))
        self.uv_tok = nn.Sequential(
            nn.Linear(2 + 4 * cfg['n_fourier'], 512), nn.GELU(), nn.Linear(512, d_tok), nn.LayerNorm(d_tok)
        )
        if cfg['ptr_type'] == 'reg':
            self.r_tok = nn.Linear(d_txt, cfg['reg_tok'])
            self.r_txt = nn.Sequential(nn.LayerNorm(d_txt), nn.Linear(d_txt, 256))
            h = cfg['reg_hidden']
            self.r_mlp = nn.Sequential(
                nn.Linear(n_img_tok * cfg['reg_tok'] + 256, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2)
            )


class PointXVLA(nn.Module):
    def __init__(self, xvla, cfg: dict, tokenizer=None, query_texts=None):
        super().__init__()
        self.xvla = xvla
        self.cfg = dict(cfg)
        self.mode = cfg['point_module_mode']
        self._cap = {}
        self._capture = False
        self.detach_ptr = False
        self.ptr_tokens_override = None
        self.last_info = {}
        if self.mode == 'off':
            return
        assert tokenizer is not None and query_texts is not None and len(query_texts) == 10
        self.pad_id = int(tokenizer.pad_token_id)
        enc = lambda txt: tokenizer(txt, return_tensors='pt', padding='max_length', max_length=50, truncation=True)[
            'input_ids'
        ]
        self.register_buffer('neutral_ids', enc([cfg['neutral_prompt']]), persistent=False)
        self.register_buffer('query_ids', enc(list(query_texts)), persistent=False)
        G = cfg['grid']
        ij = torch.stack(torch.meshgrid(torch.arange(G), torch.arange(G), indexing='ij'), -1).reshape(-1, 2).float()
        self.register_buffer('cell_xy', torch.stack([(ij[:, 1] + 0.5) / G, (ij[:, 0] + 0.5) / G], -1), persistent=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(cfg['head_init_seed']))
            self.point_module = PointHeads(cfg)
        vt = self.xvla.vlm.vision_tower
        for i in (2, 3):
            vt.blocks[i].register_forward_hook(self._hook(i))

    def _hook(self, i):
        def f(mod, inp, out):
            if self._capture:
                self._cap[i] = out[0] if isinstance(out, tuple) else out

        return f

    def encode(self, fuse_ids, image_input, image_mask):

        x = self.xvla
        B, V = image_input.shape[:2]
        flat_mask = image_mask.view(-1).to(torch.bool)
        flat_images = image_input.flatten(0, 1)
        num_valid = int(flat_mask.sum().item())
        if num_valid == 0:
            raise ValueError('At least one image view must be valid per batch.')
        valid_images = flat_images[flat_mask]
        self._capture = True
        self._cap = {}
        try:
            valid_feats = x.vlm._encode_image(valid_images)
        finally:
            self._capture = False
        N, D = valid_feats.shape[1:]
        image_features = valid_feats.new_zeros((B * V, N, D))
        image_features[flat_mask] = valid_feats
        image_features = image_features.view(B, V, N, D)
        inputs_embeds = x.vlm.get_input_embeddings()(fuse_ids)
        merged_embeds, attention_mask = x.vlm._merge_input_ids_with_image_features(image_features[:, 0], inputs_embeds)
        enc_out = x.vlm.language_model.model.encoder(attention_mask=attention_mask, inputs_embeds=merged_embeds)[0]
        aux = image_features[:, 1:].reshape(B, -1, D)
        enc = {'vlm_features': enc_out, 'aux_visual_inputs': aux}
        if self.mode == 'off':
            return enc, None, None
        assert bool(flat_mask.view(B, V)[:, 0].all()), 'agentview (view 0) must be valid'
        v0 = (torch.cumsum(flat_mask.long(), 0) - 1).view(B, V)[:, 0]
        s3, s4 = self._cap[2][v0], self._cap[3][v0]
        G = self.cfg['grid']
        g4 = int(round(math.sqrt(s4.shape[1])))
        assert s3.shape[1] == G * G and g4 * 2 == G, (s3.shape, s4.shape)
        up = s4.view(B, g4, g4, -1).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, G * G, -1)
        Fmap = torch.cat([s3, up], -1)
        return enc, Fmap, image_features[:, 0]

    def text_embed(self, ids):
        x = self.xvla
        mask = ids != self.pad_id
        emb = x.vlm.get_input_embeddings()(ids)
        h = x.vlm.language_model.model.encoder(attention_mask=mask.to(emb.dtype), inputs_embeds=emb)[0]
        a = self.point_module.t_score(h).squeeze(-1).float().masked_fill(~mask, -1e4).softmax(-1).to(h.dtype)
        return (a[..., None] * h).sum(1)

    def gt_heat(self, uv):

        G, s = self.cfg['grid'], self.cfg['sigma_cells']
        d2 = ((self.cell_xy.to(uv.dtype) - uv[..., None, :]) * G).pow(2).sum(-1)
        return (-d2 / (2 * s * s)).softmax(-1)

    def equiv_scores(self, Fn, e):

        v = self.point_module.v_mlp(Fn)
        t = self.point_module.t_mlp(e)
        s = torch.einsum('bnd,bqd->bnq', v, t) if t.dim() == 3 else torch.einsum('bnd,qd->bnq', v, t)
        return s.float() * self.point_module.logit_scale.float().exp()

    def readout_heat(self, lt):

        if self.cfg.get('readout', 'peak') == 'global':
            return lt.softmax(-1)
        G, r = self.cfg['grid'], int(self.cfg.get('peak_radius', 1))
        cxy = self.cell_xy.float()
        pk = cxy[lt.argmax(-1)]
        win = ((cxy[None] - pk[:, None]).abs() * G).amax(-1) <= r + 1e-3
        return lt.masked_fill(~win, float('-inf')).softmax(-1)

    def reg_uv(self, img_tok, e):

        B = img_tok.shape[0]
        g = self.point_module.r_tok(img_tok[:, 1:]).reshape(B, -1)
        t = self.point_module.r_txt(e)
        h = torch.cat([g[:, None].expand(-1, t.shape[1], -1), t], -1)
        return self.point_module.r_mlp(h).float().sigmoid()

    def tokens(self, uv, zfeat):
        u = self.point_module.uv_tok(fourier(uv.to(zfeat.dtype), self.cfg['n_fourier']))
        z = self.point_module.z_tok(zfeat)
        return torch.stack([u, z], 1)

    def pointer(self, Fmap, img_tok, instr_ids, oracle_uv=None):

        B = Fmap.shape[0]
        Fn = self.point_module.v_norm(Fmap)
        ids = torch.cat([instr_ids, self.query_ids.to(instr_ids.device)], 0)
        e = self.text_embed(ids)
        e_i, e_q = e[:B], e[B:]
        out = dict(logits_t=None, logits_q=None, uv_q=None)
        if self.cfg['ptr_type'] == 'equiv':
            lt = self.equiv_scores(Fn, e_i[:, None])[..., 0]
            heat = self.readout_heat(lt)
            uv = heat @ self.cell_xy.float()
            out['logits_t'] = lt
            if self.cfg['mr']:
                out['logits_q'] = self.equiv_scores(Fn, e_q)
            zfeat = (heat.to(Fn.dtype)[..., None] * Fn).sum(1)
        else:
            uv = self.reg_uv(img_tok, e_i[:, None])[:, 0]
            if self.cfg['mr']:
                out['uv_q'] = self.reg_uv(img_tok, e_q[None].expand(B, -1, -1))
            G = self.cfg['grid']
            grid = (uv * 2 - 1).view(B, 1, 1, 2).to(Fn.dtype)
            fm = Fn.view(B, G, G, -1).permute(0, 3, 1, 2)
            zfeat = F.grid_sample(fm, grid, mode='bilinear', align_corners=False).view(B, -1)
        out['uv_pred'] = uv
        if oracle_uv is not None:
            q = self.gt_heat(oracle_uv.float())
            zfeat = (q.to(Fn.dtype)[..., None] * Fn).sum(1)
            uv = oracle_uv.float()
        out['uv'] = uv
        out['tokens'] = self.tokens(uv, zfeat)
        return out

    def head(self, enc, ptr_tokens, domain_id, action_noisy_m, t, proprio_m):
        if self.ptr_tokens_override is not None:
            ptr_tokens = self.ptr_tokens_override.to(ptr_tokens)
        if self.detach_ptr:
            ptr_tokens = ptr_tokens.detach()
        aux = torch.cat([enc['aux_visual_inputs'], ptr_tokens.to(enc['aux_visual_inputs'].dtype)], 1)
        return self.xvla.transformer(
            domain_id=domain_id,
            action_with_noise=action_noisy_m,
            t=t,
            proprio=proprio_m,
            vlm_features=enc['vlm_features'],
            aux_visual_inputs=aux,
        )

    def fuse_ids(self, input_ids):
        if self.mode in ('hard', 'oracle'):
            return self.neutral_ids.to(input_ids.device).expand(input_ids.shape[0], -1)
        return input_ids

    def forward(self, input_ids, image_input, image_mask, domain_id, proprio, action, **lab):
        if self.mode == 'off':
            return self.xvla(
                input_ids=input_ids,
                image_input=image_input,
                image_mask=image_mask,
                domain_id=domain_id,
                proprio=proprio,
                action=action,
            )
        x = self.xvla
        enc, Fmap, img_tok = self.encode(self.fuse_ids(input_ids), image_input, image_mask)
        B = input_ids.shape[0]
        t = (torch.rand(1, device=input_ids.device) + torch.arange(B, device=input_ids.device) / B) % (1 - 1e-5)
        action_noisy = torch.randn_like(action) * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1)
        proprio_m, action_noisy_m = x.action_space.preprocess(proprio, action_noisy)
        P = self.pointer(
            Fmap, img_tok, input_ids, oracle_uv=lab['ptr_tgt_uv'].float() if self.mode == 'oracle' else None
        )
        pred = self.head(enc, P['tokens'], domain_id, action_noisy_m, t, proprio_m)
        ld = dict(x.action_space.compute_loss(pred, action))
        ld.update(self.pointer_losses(P, lab))
        return ld

    def pointer_losses(self, P, lab):
        G = self.cfg['grid']
        out = {}
        uvg = lab['ptr_tgt_uv'].float()
        okt = lab['ptr_tgt_legal'].bool()
        zero = P['uv_pred'].sum() * 0.0
        nt = okt.float().sum()
        if self.cfg['ptr_type'] == 'equiv':
            ce = -(self.gt_heat(uvg) * P['logits_t'].log_softmax(-1)).sum(-1)
            out['point_module_ptr_loss'] = self.cfg['lam_ptr'] * (
                (ce * okt).sum() / nt.clamp(min=1) if nt > 0 else zero
            )
        else:
            l1 = F.smooth_l1_loss(P['uv_pred'] * G, uvg * G, reduction='none', beta=1.0).sum(-1)
            out['point_module_ptr_loss'] = self.cfg['lam_ptr'] * (
                (l1 * okt).sum() / nt.clamp(min=1) if nt > 0 else zero
            )
        if self.cfg['mr']:
            leg = lab['ptr_legal'].bool()
            task = lab['ptr_task'].clamp(min=0)
            uvs = lab['ptr_uv'].float()
            nm = leg.float().sum()
            if self.cfg['ptr_type'] == 'equiv':
                lq = P['logits_q'].gather(2, task[:, None, :].expand(-1, P['logits_q'].shape[1], -1))
                ce = -(self.gt_heat(uvs) * lq.permute(0, 2, 1).log_softmax(-1)).sum(-1)
            else:
                pq = P['uv_q'].gather(1, task[..., None].expand(-1, -1, 2))
                ce = F.smooth_l1_loss(pq * G, uvs * G, reduction='none', beta=1.0).sum(-1)
            out['point_module_mr_loss'] = self.cfg['lam_mr'] * ((ce * leg).sum() / nm.clamp(min=1) if nm > 0 else zero)
            out['m_mr_n'] = nm.detach()
        with torch.no_grad():
            err = ((P['uv_pred'] - uvg) * G).norm(dim=-1)
            out['m_ptr_err_cells'] = (err * okt).sum() / nt.clamp(min=1)
            out['m_ptr_hit1'] = ((err <= 1.0).float() * okt).sum() / nt.clamp(min=1)
            out['m_ptr_n'] = nt
        return out

    @torch.no_grad()
    def generate_actions(self, input_ids, image_input, image_mask, domain_id, proprio, steps=10, oracle_uv=None):
        if self.mode == 'off':
            self.last_info = {}
            return self.xvla.generate_actions(
                input_ids=input_ids,
                image_input=image_input,
                image_mask=image_mask,
                domain_id=domain_id,
                proprio=proprio,
                steps=steps,
            )
        self.eval()
        x = self.xvla
        enc, Fmap, img_tok = self.encode(self.fuse_ids(input_ids), image_input, image_mask)
        if self.mode == 'oracle':
            assert oracle_uv is not None, 'oracle mode needs the GT target point'
        P = self.pointer(Fmap, img_tok, input_ids, oracle_uv=oracle_uv)
        self.last_info = dict(uv_pred=P['uv_pred'].float().cpu().numpy(), uv_used=P['uv'].float().cpu().numpy())
        B = input_ids.shape[0]
        D = x.action_space.dim_action
        x1 = torch.randn(B, x.num_actions, D, device=proprio.device, dtype=proprio.dtype)
        action = torch.zeros_like(x1)
        steps = max(1, int(steps))
        for i in range(steps, 0, -1):
            t = torch.full((B,), i / steps, device=proprio.device, dtype=proprio.dtype)
            x_t = x1 * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1)
            proprio_m, x_t_m = x.action_space.preprocess(proprio, x_t)
            action = self.head(enc, P['tokens'], domain_id, x_t_m, t, proprio_m)
        return x.action_space.postprocess(action)


def split_state_dict(sd):
    base, heads = {}, {}
    for k, v in sd.items():
        for s in ('_fsdp_wrapped_module.', '_checkpoint_wrapped_module.'):
            k = k.replace(s, '')
        if k.startswith('module.'):
            k = k[len('module.') :]
        if k.startswith('xvla.'):
            base[k[len('xvla.') :]] = v
        elif k.startswith('point_module.'):
            heads[k[len('point_module.') :]] = v
        else:
            raise KeyError(k)
    return base, heads


def save_heads(heads, cfg, out_dir):
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    if heads:
        save_file(
            {k: v.detach().to('cpu', torch.float32).contiguous().clone() for k, v in heads.items()},
            str(out_dir / 'point_module_heads.safetensors'),
        )
    (out_dir / 'point_module_config.json').write_text(json.dumps(cfg, indent=1))


def load_policy(ckpt, device='cuda', mode_override=None):

    from transformers import AutoModel, AutoProcessor
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import xvla_point_module_data as XB

    ckpt = Path(ckpt)
    base = AutoModel.from_pretrained(
        str(ckpt), trust_remote_code=True, local_files_only=True, torch_dtype=torch.float32, attn_implementation='eager'
    )
    proc = AutoProcessor.from_pretrained(str(ckpt), trust_remote_code=True, local_files_only=True)
    cfgf = ckpt / 'point_module_config.json'
    cfg = make_config(**json.loads(cfgf.read_text())) if cfgf.exists() else make_config(point_module_mode='off')
    if mode_override:
        cfg['point_module_mode'] = mode_override
    m = (
        PointXVLA(base, cfg, proc.tokenizer, XB.query_texts())
        if cfg['point_module_mode'] != 'off'
        else PointXVLA(base, cfg)
    )
    if cfg['point_module_mode'] != 'off':
        from safetensors.torch import load_file

        missing, unexpected = m.point_module.load_state_dict(
            load_file(str(ckpt / 'point_module_heads.safetensors')), strict=True
        )
    return m.to(device).eval(), proc, cfg
