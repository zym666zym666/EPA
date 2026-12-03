# ADAPT-Z baseline (Huang et al.), ported from the official implementation
# https://github.com/xiannanhuang/ADAPT-Z (built on DSOF, ICLR 2025).
#
# Faithful port of adapt_z.py::Ada_fineture.online to this framework (iTransformer):
#   - latent space: persistent parameter z of shape (B, C, d_model), injected at the
#     output of encoder layer z_loc (official main config: iTransformer, z_loc=2);
#   - update: (i) forward the matured batch with the persistent z, backward,
#     his_grad = mean(z.grad); (ii) z' = adapter(feature, his_grad), forward, loss,
#     then update adapter + model.projection (official optimizer2);
#   - warm-up: the official train() pretrains the adapter for 3 epochs on train with
#     model selection on val;
#   - maturity: the official buffer semantics (a window becomes usable once its labels
#     arrive after pred_len steps) matches the matured-only protocol here.
#
# Deviations: the official settings store lr per (dataset, pred_len); this port uses
# the common iTransformer values (online_lr 3e-5, adp_online_lr 3e-4, adapter_lr 1e-3),
# all overridable via config. The first dimension of z is fixed at 64 (= this
# framework's TTA batch); the official value is max(batch, batch_size2), the same
# semantics since z is sliced by the actual batch.
#
# STRICT=True (a stricter variant added here, not official): the official train warm-up
# and projection fine-tuning both break source-free / frozen-backbone, so STRICT
# disables both; the adapter's last layer is zero-initialized (z=0 reproduces the frozen
# baseline) and only matured test-stream windows are used afterwards.
# Neutral self-check: ADAPTZ_NEUTRAL=1 forces the correction to zero, so the output must
# equal the frozen backbone exactly (validates the hand-written forward).
# Time marks must be passed exactly as forecast() does: this repo's iTransformer uses
# ignore_stamp=False, and omitting them changes the token count from C+n_marks to C
# (measured: ~31% worse on ETTh1/720).

import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from models.forecast import forecast as _forecast
from datasets.loader import get_test_dataloader
from utils.misc import prepare_inputs


class ZAdapter(nn.Module):
    """Line-by-line port of the official build_adapter::Adapter (lr per coordinate)."""


    def __init__(self, d_model, z_dim, n_var):
        super().__init__()
        self.linear = nn.Linear(z_dim, 64)
        self.linear_ = nn.Linear(d_model, 64)
        self.linear2 = nn.Linear(64, 64)
        self.linear3 = nn.Linear(64, z_dim)
        self.lr = nn.Parameter(torch.ones(n_var, z_dim))

    def forward(self, feature, his_grad):
        # feature: (B, C, D), his_grad: (C, D)
        g = (his_grad * self.lr).unsqueeze(0).repeat(feature.size(0), 1, 1)
        x = self.linear(feature) + self.linear_(g)
        x = torch.relu(x)
        x = self.linear2(x)
        x = torch.relu(x)
        return self.linear3(x)


class AdaptZAdapter:
    def __init__(self, cfg, model, norm_module=None):
        self.cfg = cfg
        self.model = model
        self.norm_module = norm_module

        C = cfg.DATA.N_VAR
        name = cfg.MODEL.NAME
        # two injection modes:
        #   latent -- backbone exposes a (B, C, D) layer output; z is added there
        #   output -- hidden states are not (B, C, D); inject z in the de-normalized space
        if name == 'iTransformer':
            self._mode = 'latent'
            self.z_dim = cfg.MODEL.d_model
            self.z_loc = cfg.TTA.ADAPT_Z.Z_LOC
            proj_params = list(self.model.projection.parameters())
        elif name == 'DLinear':
            # single-layer linear model: the only layer is the Linear_Seasonal/Trend output
            self._mode = 'latent'
            self.z_dim = cfg.DATA.PRED_LEN
            self.z_loc = 1
            proj_params = (list(self.model.Linear_Seasonal.parameters())
                           + list(self.model.Linear_Trend.parameters()))
        elif name == 'PatchTST':
            self._mode = 'output'
            self.z_dim = cfg.DATA.PRED_LEN
            self.z_loc = cfg.MODEL.e_layers
            proj_params = list(self.model.head.parameters())
        else:
            self._mode = 'output'
            self.z_dim = cfg.DATA.PRED_LEN
            self.z_loc = 1
            proj_params = []
        self.mse_all, self.mae_all = [], []
        self.n_adapt = 0

        # persistent z parameter (official self.z)
        self.z = nn.Parameter(torch.zeros(cfg.TTA.ADAPT_Z.BATCH, C, self.z_dim).cuda())
        self.adapter = ZAdapter(self.z_dim, self.z_dim, C).cuda()
        # STRICT: stricter variant (not official) -- no source data, no backbone update
        # zero-initialized last layer: z starts at 0 (output = frozen baseline)
        self.strict = bool(cfg.TTA.ADAPT_Z.STRICT)
        if self.strict:
            nn.init.zeros_(self.adapter.linear3.weight)
            nn.init.zeros_(self.adapter.linear3.bias)
        self.opt_adapter = torch.optim.Adam(self.adapter.parameters(), lr=cfg.TTA.ADAPT_Z.ADAPTER_LR)
        self.opt_proj = (torch.optim.Adam(proj_params, lr=cfg.TTA.ADAPT_Z.ONLINE_LR)
                         if (proj_params and not self.strict) else None)
        self.his_grad = torch.zeros(C, self.z_dim).cuda()

        if not self.strict:
            self._warmup()

    # ---- output-space injection (generic path for non-iTransformer backbones) ----
    def _z_forward_output(self, x_enc, x_mark_enc, z, base=None):
        """Inject z in the normalized output space.

        The framework normalizes inside forecast(), so the input is normalized here and z
        is injected directly in that space. Do not re-apply (out - mu) / sd: it would
        scale the effect of z by sd and blow up on large-variance datasets.

        base: the precomputed frozen output (B, C, H). z does not enter the model
        forward, so one backbone pass serves both the z=None feature and the
        z-injected prediction.
        """

        model, cfg = self.model, self.cfg
        H = cfg.DATA.PRED_LEN
        B = x_enc.shape[0]
        means = x_enc.mean(1, keepdim=True).detach()
        stdev = torch.sqrt(torch.var(x_enc - means, dim=1, keepdim=True,
                                     unbiased=False) + 1e-5).detach()
        if base is None:
            x_enc_n = (x_enc - means) / stdev
            dec = torch.zeros(B, cfg.DATA.LABEL_LEN + H, x_enc.shape[-1], device=x_enc.device)
            dec_stamp = torch.zeros(B, cfg.DATA.LABEL_LEN + H, x_mark_enc.shape[-1],
                                    device=x_mark_enc.device)
            with torch.no_grad():
                out = model(x_enc_n, x_mark_enc, dec, dec_stamp)[:, -H:, :]
            feature = out.permute(0, 2, 1)
        else:
            feature = base
        if z is not None:
            feature = feature + z[:B]
        mu = means[:, 0, :].unsqueeze(1).repeat(1, H, 1)
        sd = stdev[:, 0, :].unsqueeze(1).repeat(1, H, 1)
        pred = feature.permute(0, 2, 1) * sd + mu
        return pred, feature

    def _z_forward(self, x_enc, x_mark_enc, z, base=None):
        if self._mode == 'output':
            return self._z_forward_output(x_enc, x_mark_enc, z, base=base)
        if self.cfg.MODEL.NAME == 'DLinear':
            return self._z_forward_dlinear(x_enc, x_mark_enc, z)
        model = self.model
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc_n = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc_n, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc_n = x_enc_n / stdev

        # time marks must be passed as forecast() does (ignore_stamp=False here)
        # omitting them changes the token count from C+n_marks to C
        # (measured: ~31% worse on ETTh1/720)
        # (measured: ~31% worse on ETTh1/720)
        enc_out = model.enc_embedding(x_enc_n, x_mark_enc)
        n_var = x_enc.shape[-1]
        feature = None
        for idx, attn_layer in enumerate(model.encoder.attn_layers):
            enc_out, _ = attn_layer(enc_out)
            if idx + 1 == self.z_loc:
                # inject/extract on variate tokens only; time-mark tokens are untouched
                feature = enc_out[:, :n_var].clone().requires_grad_(True)
                if z is not None:
                    enc_out = torch.cat(
                        [enc_out[:, :n_var] + z[:enc_out.shape[0]], enc_out[:, n_var:]], dim=1)
        if model.encoder.norm is not None:
            enc_out = model.encoder.norm(enc_out)
        pred = model.projection(enc_out).permute(0, 2, 1)[:, :, :x_enc.shape[-1]]
        pred = pred * stdev[:, 0, :].unsqueeze(1).repeat(1, pred.shape[1], 1)
        pred = pred + means[:, 0, :].unsqueeze(1).repeat(1, pred.shape[1], 1)
        return pred, feature

    # ---- DLinear latent injection: add z to the single linear output ----
    def _z_forward_dlinear(self, x_enc, x_mark_enc, z):
        model, cfg = self.model, self.cfg
        H = cfg.DATA.PRED_LEN
        B = x_enc.shape[0]
        means = x_enc.mean(1, keepdim=True).detach()
        stdev = torch.sqrt(torch.var(x_enc - means, dim=1, keepdim=True,
                                     unbiased=False) + 1e-5).detach()
        x_enc_n = (x_enc - means) / stdev
        out = model.encoder(x_enc_n)  # (B, H, C): output of the linear layer
        feature = out.permute(0, 2, 1)        # (B, C, H)
        if z is not None:
            feature = feature + z[:B]
        mu = means[:, 0, :].unsqueeze(1).repeat(1, H, 1)
        sd = stdev[:, 0, :].unsqueeze(1).repeat(1, H, 1)
        pred = feature.permute(0, 2, 1) * sd + mu
        return pred, feature

    def _warmup(self):
        """Official train(): 3 epochs of adapter pretraining on train, selection on val."""

        cfg = self.cfg
        from datasets.loader import get_train_dataloader, get_val_dataloader
        from utils.misc import set_seeds
        set_seeds(cfg.SEED)
        self.model.eval()
        best_val, best_state = float('inf'), None
        for _ in range(3):
            for inputs in get_train_dataloader(cfg):
                e, es, d, ds = prepare_inputs(inputs)
                e, es, d, ds = e.cuda(), es.cuda(), d.cuda(), ds.cuda()
                y = d[:, -cfg.DATA.PRED_LEN:, :].float()
                with torch.no_grad():
                    _, feature = self._z_forward(e, es, None)
                z = self.adapter(feature, self.his_grad)
                pred, _ = self._z_forward(e, es, z, base=feature)
                loss = F.mse_loss(pred, y)
                self.opt_adapter.zero_grad()
                loss.backward()
                self.opt_adapter.step()
            for inputs in get_val_dataloader(cfg):
                e, es, d, ds = prepare_inputs(inputs)
                e, es, d, ds = e.cuda(), es.cuda(), d.cuda(), ds.cuda()
                y = d[:, -cfg.DATA.PRED_LEN:, :].float()
                with torch.no_grad():
                    _, feature = self._z_forward(e, es, None)
                z = self.adapter(feature, self.his_grad)
                pred, _ = self._z_forward(e, es, z, base=feature)
                v = F.mse_loss(pred, y).item()
                if v < best_val:
                    best_val, best_state = v, copy.deepcopy(self.adapter.state_dict())
        if best_state is not None:
            self.adapter.load_state_dict(best_state)

    def adapt(self):
        self.model.eval()
        cfg = self.cfg
        loader = get_test_dataloader(cfg)

        enc_b, encs_b, dec_b, decs_b = [], [], [], []
        for inputs in loader:
            e, es, d, ds = prepare_inputs(inputs)
            enc_b.append(e.cpu()); encs_b.append(es.cpu())
            dec_b.append(d.cpu()); decs_b.append(ds.cpu())
        enc_all = torch.cat(enc_b, dim=0)
        enc_stamp_all = torch.cat(encs_b, dim=0)
        dec_all = torch.cat(dec_b, dim=0)
        dec_stamp_all = torch.cat(decs_b, dim=0)

        n = len(enc_all)
        bsz = cfg.TTA.ADAPT_Z.BATCH
        H = cfg.DATA.PRED_LEN
        self.mse_all, self.mae_all = [], []

        i0 = 0
        while i0 < n:
            i1 = min(i0 + bsz, n)
            # 1) predict the current batch with z from adapter(feature_now, his_grad)
            with torch.no_grad():
                e = enc_all[i0:i1].cuda()
                stamp = enc_stamp_all[i0:i1].cuda()
                y_now = dec_all[i0:i1].cuda()[:, -H:, :].float()
                _, feature = self._z_forward(e, stamp, None)
                # neutral self-check: ADAPTZ_NEUTRAL=1 zeroes the correction; output must
                # equal the frozen backbone (validates the handwritten forward)
                z = None if os.environ.get('ADAPTZ_NEUTRAL') else self.adapter(feature, self.his_grad)
                pred, _ = self._z_forward(e, stamp, z, base=feature)
                mse = F.mse_loss(pred, y_now, reduction='none').mean(dim=(-2, -1))
                mae = F.l1_loss(pred, y_now, reduction='none').mean(dim=(-2, -1))
                self.mse_all.append(mse.detach().cpu().numpy())
                self.mae_all.append(mae.detach().cpu().numpy())
                if os.environ.get('ADAPTZ_DUMP'):
                    if getattr(self, "_dump_preds", None) is None:
                        self._dump_preds, self._dump_gts = [], []
                    self._dump_preds.append(pred.detach().cpu().numpy())
                    self._dump_gts.append(y_now.detach().cpu().numpy())

            # 2) matured-batch update (official buffer semantics, protocol D(delta))
            m = i0 - H - cfg.TTA.LABEL_DELAY
            if m >= 0 and not os.environ.get('ADAPTZ_NEUTRAL'):
                m1 = min(m + (i1 - i0), n)
                e_m = enc_all[m:m1].cuda()
                d_m = dec_all[m:m1].cuda()
                y_m = d_m[:, -H:, :].float()

                self.model.eval()
                stamp_m = enc_stamp_all[m:m1].cuda()
                # the frozen output is computed once and shared by (1) and (2)
                with torch.no_grad():
                    _, feature_m = self._z_forward(e_m, stamp_m, None)
                # (1) forward the persistent z -> his_grad = mean(z.grad)
                out, _ = self._z_forward(e_m, stamp_m, self.z, base=feature_m)
                loss = F.mse_loss(out, y_m)
                if self.z.grad is not None:
                    self.z.grad = None
                loss.backward()
                if self.z.grad is not None:
                    self.his_grad = self.z.grad.detach().mean(dim=0)

                # (2) z' = adapter(feature, his_grad) -> update adapter + projection
                z_new = self.adapter(feature_m, self.his_grad)
                pred_m, _ = self._z_forward(e_m, stamp_m, z_new, base=feature_m)
                loss2 = F.mse_loss(pred_m, y_m)
                self.opt_adapter.zero_grad()
                if self.opt_proj is not None:
                    self.opt_proj.zero_grad()
                loss2.backward()
                self.opt_adapter.step()
                if self.opt_proj is not None:
                    self.opt_proj.step()
                self.n_adapt += 1

            i0 = i1

        self.mse_all = np.concatenate(self.mse_all)
        self.mae_all = np.concatenate(self.mae_all)

        _dump = os.environ.get('ADAPTZ_DUMP')
        if _dump and getattr(self, '_dump_preds', None):
            np.savez_compressed(_dump,
                                adapted=np.concatenate(self._dump_preds),
                                trues=np.concatenate(self._dump_gts))

    def count_parameters(self):
        pass

    def print_results(self):
        combined = {
            "model": "ADAPT-Z",
            "final_results": {
                "adaptation_count": int(self.n_adapt),
                "test_mse": float(self.mse_all.mean()),
                "test_mae": float(self.mae_all.mean()),
            },
        }
        print(json.dumps(combined, indent=2))

    def adapt_simple(self):
        self.adapt()


def build_adapter(cfg, model, norm_module=None):
    return AdaptZAdapter(cfg, model, norm_module=norm_module)
