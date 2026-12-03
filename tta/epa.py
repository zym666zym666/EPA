
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.forecast import forecast
from datasets.loader import get_test_dataloader
from utils.misc import prepare_inputs
from config import get_norm_method

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

REFIT = 64

class EPAAdapter(nn.Module):

    def __init__(self, cfg, model, norm_module=None):
        super().__init__()
        self.cfg = cfg
        self.model = model
        self.norm_method = get_norm_method(cfg)
        self.norm_module = norm_module
        self.test_loader = get_test_dataloader(cfg)
        self.test_data = self.test_loader.dataset.test
        cfg.TEST.BATCH_SIZE = len(self.test_loader.dataset)
        cfg.DATA_LOADER.NUM_WORKERS = 0
        cfg.DATA_LOADER.PIN_MEMORY = False
        self.test_loader = get_test_dataloader(cfg)

        H = cfg.DATA.PRED_LEN
        C = cfg.DATA.N_VAR
        self.H, self.C = H, C
        self.batch_size = cfg.TTA.EPA.BATCH_SIZE
        self.lam = cfg.TTA.EPA.LAM
        self.eta = cfg.TTA.EPA.ETA
        self.df = cfg.TTA.EPA.DF
        self.phase_min = cfg.TTA.EPA.PHASE_MIN
        self.use_phase = cfg.TTA.EPA.USE_PHASE
        self.K = int(getattr(cfg.TTA.EPA, 'RANK_K', 32))
        i = np.arange(self.K)[:, None]
        j = np.arange(H)[None, :]
        Phi = np.cos(np.pi * (2 * j + 1) * i / (2.0 * H))
        Phi[0] /= np.sqrt(2.0)
        self.Phi = (Phi * np.sqrt(2.0 / H)).astype(np.float64)
        self.d_p = 2 * self.K + 96 + (4 if self.use_phase else 0)
        self.d_n = 2 * self.K + 96
        self.dff = cfg.TTA.EPA.DFF
        self._enc_np = None
        dev = os.environ.get('EPA_DEVICE', 'auto')
        self._gpu = (dev == 'gpu' or (dev == 'auto' and torch.cuda.is_available()))
        self.EYE_p = self.EYE_n = None
        self._Abuf = None
        self.GBh = self.MBh = None
        if self._gpu:
            self._dev = 'cuda:0'
            self._gGBh = torch.zeros(C, self.d_p, self.d_p, device=self._dev,
                                     dtype=torch.float64)
            self._gMBh = torch.zeros(C, self.d_p, self.K, device=self._dev,
                                     dtype=torch.float64)
            self._gEye_p = torch.eye(self.d_p, device=self._dev,
                                     dtype=torch.float64)[None]
            self._gEye_n = torch.eye(self.d_n, device=self._dev,
                                     dtype=torch.float64)[None]
            self._XYbuf = np.zeros((C, 8 * self.batch_size, self.d_p + self.K))
            self._nfill = 0
            self._gPad = torch.eye(self.d_p - self.d_n, device=self._dev,
                                   dtype=torch.float64)
            self._gZero = torch.zeros(C, self.d_p - self.d_n, self.K,
                                      device=self._dev, dtype=torch.float64)
        else:
            self.EYE_p = np.eye(self.d_p, dtype=np.float64)[None]
            self.EYE_n = np.eye(self.d_n, dtype=np.float64)[None]
            self._Abuf = {cn: np.empty((C, self.d_p, self.d_p))
                          for cn in ('p', 'n')}
            self.GBh = np.zeros((C, self.d_p, self.d_p))
            self.MBh = np.zeros((C, self.d_p, self.K))

        for p_ in self.model.parameters():
            p_.requires_grad_(False)
        if self.norm_module is not None:
            for p_ in self.norm_module.parameters():
                p_.requires_grad_(False)
        self.model.eval()
        if self.norm_module is not None:
            self.norm_module.eval()

        self.G1h = np.zeros(C)
        self.M1h = np.zeros(C)
        self.beta_h = np.zeros(C)
        self.solve_tick = 0
        self._dw_on = os.environ.get('EPA_DUMP', '0') == '1'
        self._dw_pred, self._dw_final, self._dw_gt = [], [], []
        self._dw_w, self._dw_gam = [], []
        self.B_d = {'p': np.zeros((C, self.d_p, self.K)),
                    'n': np.zeros((C, self.d_n, self.K))}
        self.have_h2 = {'p': False, 'n': False}
        self.EK = ('h1', 'p', 'n')
        self.gammas = [float(x) for x in str(cfg.TTA.EPA.GAMMAS).split(',')]
        self.G = len(self.gammas)
        self._gam = np.asarray(self.gammas)
        self.accM = np.zeros((3, self.G, self.C))
        self.accF = np.zeros((3, self.G, self.C))
        self.w_mass = np.full((3, self.C), 1.0 / 3)
        self.w_sub = np.full((3, self.G, self.C), 1.0 / self.G)
        self.listen = np.zeros((3, self.C))
        self.gam_eff = np.full((3, self.C), float(np.mean(self.gammas)))
        self.pred_step_end = {}
        self.pending = {}
        n_test = len(self.test_loader.dataset)
        self._n_test = n_test
        self._rb = H + self.batch_size
        self.res_by_win = np.zeros((self._rb, H, C), dtype=np.float64)
        self.res_coef = np.zeros((self._rb, self.K, C), dtype=np.float64)
        self.res_ss = np.zeros(C)
        self.res_cnt = 0
        self.obs_hist = []
        self.P1 = None
        self.origin_base = max(96, H + 96)
        self.mse_all = []
        self.mae_all = []
        self.mse_expert = {k: [] for k in ('zero', 'h1', 'p', 'n')}

    def _proj(self, x):
        return np.matmul(self.Phi, x)

    def _recon(self, c):
        return np.matmul(self.Phi.T, c)

    def _period(self):
        if self.P1 is not None:
            return self.P1
        if len(self.obs_hist) < self.phase_min:
            return None
        ser = np.asarray(self.obs_hist, dtype=np.float64)
        amp = np.abs(np.fft.rfft(ser - ser.mean()))
        amp[0] = 0; amp[1] = 0
        self.P1 = int(np.clip(round(len(ser) / max(np.argmax(amp), 1)), 6, 2000)) \
            if amp.sum() > 0 else 24
        return self.P1

    def _solve_beta(self, cn):
        d = self.d_p if cn == 'p' else self.d_n
        lam = self.lam * np.trace(self.GBh[:, :d, :d], axis1=1, axis2=2) / d \
            * max(1.0, d / max(self.res_cnt, 1)) + 1e-8
        Eye = self.EYE_p if cn == 'p' else self.EYE_n
        np.multiply(Eye, lam[:, None, None], out=self._Abuf[cn][:, :d, :d])
        np.add(self.GBh[:, :d, :d], self._Abuf[cn][:, :d, :d],
               out=self._Abuf[cn][:, :d, :d])
        self.B_d[cn] = np.linalg.solve(self._Abuf[cn][:, :d, :d], self.MBh[:, :d])
        self.have_h2[cn] = True

    def _score(self, rec, r, Yc, sub=8):
        gam = self._gam
        B = r.shape[0]
        df_s = self.df ** (sub / max(B, 1))
        dff_s = self.dff ** (sub / max(B, 1))
        den = float((Yc ** 2).sum()) + 1e-12
        for i, k in enumerate(self.EK):
            if k not in rec['deltas']:
                continue
            d_k = rec['deltas'][k]
            for s0 in range(0, B, sub):
                rs = Yc[s0:s0 + sub]
                ds = d_k[s0:s0 + sub]
                if rs.shape[0] == 0:
                    continue
                pr = (rs * ds).sum(axis=(0, 1))
                ee = (ds ** 2).sum(axis=(0, 1))
                gain = (2 * gam[:, None] * pr[None, :] - (gam ** 2)[:, None] * ee[None, :]) / den
                self.accM[i] = df_s * self.accM[i] + gain.mean(axis=1)[:, None]
                self.accF[i] = dff_s * self.accF[i] + gain

    def _reweight(self):
        mx = np.maximum(self.accM.max(axis=(0, 1)), 0.0)
        e = np.exp(self.eta * (self.accM - mx[None, None, :]))
        Z = e.sum(axis=(0, 1))
        w1 = e / Z[None, None, :]
        mass = w1.sum(axis=1)
        sub = np.exp(self.eta * (self.accF - self.accF.max(axis=1, keepdims=True)))
        self.w_sub = sub / sub.sum(axis=1, keepdims=True)
        z2 = mass.sum(axis=0)
        self.w_mass = mass / z2[None, :]
        self.gam_eff = np.einsum('igc,g->ic', self.w_sub, np.asarray(self.gammas))

    def _train(self, rec, r, Yn):
        E = rec['E']
        self.G1h += (E ** 2).sum(axis=(0, 1), dtype=np.float64)
        self.M1h += (E * r).sum(axis=(0, 1), dtype=np.float64)
        self.beta_h = self.M1h / (self.G1h + self.lam * self.G1h + 1e-12)
        B = rec['B']
        if self._gpu:
            XY = self._XYbuf
            f0 = self._nfill
            XY[:, f0:f0 + B, :self.d_p] = rec['feats']['p']
            XY[:, f0:f0 + B, self.d_p:] = Yn
            self._nfill = f0 + B
            self.solve_tick += 1
            if self.solve_tick % 8 == 0 or not self.have_h2['p']:
                n = self._nfill
                t = torch.from_numpy(XY[:, :n]).to(self._dev, non_blocking=True)
                xt = t[:, :, :self.d_p]
                g = torch.bmm(xt.transpose(1, 2), t)
                self._gGBh += g[:, :, :self.d_p]
                self._gMBh += g[:, :, self.d_p:]
                self._nfill = 0
                self._solve_beta_gpu()
            return
        XYb = np.empty((self.C, B, self.d_p + self.K))
        XYb[:, :, :self.d_p] = rec['feats']['p']
        XYb[:, :, self.d_p:] = Yn
        XT = XYb[:, :, :self.d_p].transpose(0, 2, 1)
        G = np.matmul(XT, XYb)
        self.GBh += G[:, :, :self.d_p]
        self.MBh += G[:, :, self.d_p:]
        self.solve_tick += 1
        if self.solve_tick % 8 == 0 or not self.have_h2['p']:
            for cn in ('p', 'n'):
                self._solve_beta(cn)

    def _drain(self):
        while self.pred_step_end and \
                self.cur_step >= min(self.pred_step_end) + self.cfg.TTA.LABEL_DELAY:
            j = min(self.pred_step_end)
            self.pred_step_end.pop(j)
            rec = self.pending.pop(j)
            pred, gt = rec['pred'], rec['gt']
            r = gt - pred
            Yc = self._proj(r)
            j0, j1, B = rec['j0'], rec['j1'], rec['B']

            self._score(rec, r, Yc)
            self._reweight()
            self._train(rec, r, Yc.transpose(2, 0, 1))

            widx = (j0 + np.arange(B)) % self._rb
            self.res_by_win[widx] = r
            self.res_coef[widx] = Yc
            self.res_ss += (r ** 2).sum(axis=(0, 1), dtype=np.float64)
            self.res_cnt += B

    def _solve_beta_gpu(self):
        C, d_p, d_n = self.C, self.d_p, self.d_n
        rc = max(self.res_cnt, 1)
        tr_p = torch.diagonal(self._gGBh, dim1=1, dim2=2).sum(dim=1)
        tr_n = torch.diagonal(self._gGBh[:, :d_n, :d_n], dim1=1, dim2=2).sum(dim=1)
        lam_p = self.lam * tr_p / d_p * max(1.0, d_p / rc) + 1e-8
        lam_n = self.lam * tr_n / d_n * max(1.0, d_n / rc) + 1e-8
        Ap = self._gGBh + lam_p[:, None, None] * self._gEye_p
        An = torch.zeros_like(self._gGBh)
        An[:, :d_n, :d_n] = self._gGBh[:, :d_n, :d_n] \
            + lam_n[:, None, None] * self._gEye_n
        An[:, d_n:, d_n:] = self._gPad
        Mn = torch.cat([self._gMBh[:, :d_n], self._gZero], dim=1)
        A = torch.cat([Ap, An], dim=0)
        M = torch.cat([self._gMBh, Mn], dim=0)
        L = torch.linalg.cholesky(A)
        sol = torch.cholesky_solve(M, L).cpu().numpy()
        self.B_d['p'] = sol[:C]
        self.B_d['n'] = sol[C:, :d_n]
        self.have_h2['p'] = True
        self.have_h2['n'] = True

    def _features(self, pred, enc_window, j0, j1):
        B = pred.shape[0]
        y_last = enc_window[:, -1, :]
        E = pred - y_last[:, None, :]
        res_prof = np.zeros((B, self.K, self.C), dtype=np.float64)
        src = np.arange(j0, j1) - self.H
        ok = src >= 0
        res_prof[ok] = self.res_coef[src[ok] % self._rb]
        P1 = self._period()
        if P1 is None:
            ph = np.zeros((B, 4), dtype=np.float64)
        else:
            t = (self.origin_base + np.arange(j0, j1, dtype=np.float64))[:, None]
            ang = 2 * np.pi * t / P1
            ph = np.hstack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)])
        base = self._proj(pred).transpose(2, 0, 1)
        obs = enc_window.transpose(2, 0, 1)
        res = res_prof.transpose(2, 0, 1)
        common = [base, obs, res]
        ph3 = np.broadcast_to(ph[None], (self.C, ph.shape[0], ph.shape[1]))
        fp = np.concatenate(common + ([ph3] if self.use_phase else []), axis=2)
        feats = {'p': fp, 'n': fp[:, :, :self.d_n] if self.use_phase else fp}
        return feats, E

    def adapt(self):
        if threadpool_limits is None:
            return self._adapt()
        with threadpool_limits(limits=int(os.environ.get('EPA_BLAS_THREADS', '1'))):
            return self._adapt()

    def _adapt(self):
        batch_start = 0
        batch_end = 0
        batch_idx = 0
        self.cur_step = self.cfg.DATA.SEQ_LEN - 2

        for _, inputs in enumerate(self.test_loader):
            enc_all, enc_stamp_all, dec_all, dec_stamp_all = prepare_inputs(inputs)

            N_all = len(enc_all)
            pred_all = np.zeros((N_all, self.H, self.C), dtype=np.float64)
            gt_all = np.zeros((N_all, self.H, self.C), dtype=np.float64)
            chunk = 64
            for s0 in range(0, N_all, chunk):
                s1 = min(s0 + chunk, N_all)
                pc, gc = forecast(
                    self.cfg,
                    (enc_all[s0:s1], enc_stamp_all[s0:s1], dec_all[s0:s1], dec_stamp_all[s0:s1]),
                    self.model, self.norm_module)
                pred_all[s0:s1] = pc.detach().cpu().numpy().astype(np.float64)
                gt_all[s0:s1] = gc.detach().cpu().numpy().astype(np.float64)

            while batch_end < len(enc_all):
                batch_end = min(batch_start + self.batch_size, len(enc_all))
                B = batch_end - batch_start
                self.cur_step += B
                self._drain()

                pred = pred_all[batch_start:batch_end]
                ground_truth = gt_all[batch_start:batch_end]
                if self._enc_np is None:
                    self._enc_np = enc_all.detach().cpu().numpy().astype(np.float64)
                enc_window = self._enc_np[batch_start:batch_end]
                j0, j1 = batch_start, batch_end

                feats, E = self._features(pred, enc_window, j0, j1)

                ramp_h1 = min(1.0, self.res_cnt / REFIT)
                ramp_h2 = min(1.0, self.res_cnt / (4.0 * self.d_p))

                deltas = {}
                if self.have_h2['p'] and self.res_cnt > 0:
                    Eh = self._proj(E)
                    deltas['h1'] = Eh * self.beta_h[None, None, :] * ramp_h1
                    deltas['p'] = (np.matmul(feats['p'], self.B_d['p'])
                                   * ramp_h2).transpose(1, 2, 0)
                    deltas['n'] = (np.matmul(feats['n'], self.B_d['n'])
                                   * ramp_h2).transpose(1, 2, 0)

                gam_eff = self.gam_eff
                ramp = np.array([ramp_h1, ramp_h2, ramp_h2])[:, None]
                self.listen = self.w_mass * gam_eff * ramp
                d_coef = np.zeros((pred.shape[0], self.K, self.C))
                for i, k in enumerate(self.EK):
                    d_coef += self.w_mass[i][None, None, :] * gam_eff[i][None, None, :] * deltas.get(k, 0)
                d_mix = self._recon(d_coef)
                d_mix = np.clip(d_mix, -1.0, 1.0)
                final_pred = pred + d_mix

                if self._dw_on and pred.shape[-1] >= 1:
                    self._dw_pred.append(pred.copy())
                    self._dw_final.append(final_pred.copy())
                    self._dw_gt.append(ground_truth.copy())
                    self._dw_w.append(self.w_mass.mean(axis=1).copy())
                    _gm = (self.w_sub * np.asarray(self.gammas)[None, :, None]).sum(axis=1)[:, 0] / self.w_sub.sum(axis=1)[:, 0]
                    self._dw_gam.append(np.asarray(_gm).copy())
                d = final_pred - ground_truth
                mse = (d * d).mean(axis=(1, 2))
                mae = np.abs(d).mean(axis=(1, 2))
                self.mse_all.append(mse)
                self.mae_all.append(mae)
                if os.environ.get('EPA_DIAG') == '1':
                    d0 = pred - ground_truth
                    self.mse_expert['zero'].append((d0 * d0).mean(axis=(1, 2)))
                    for k, d_k in deltas.items():
                        dd = (pred + np.einsum('kh,bkc->bhc', self.Phi, d_k)) - ground_truth
                        self.mse_expert[k].append((dd * dd).mean(axis=(1, 2)))

                self.pred_step_end[batch_idx] = self.cur_step + self.H
                self.pending[batch_idx] = {
                    'pred': pred, 'gt': ground_truth, 'E': E, 'feats': feats,
                    'deltas': deltas, 'j0': j0, 'j1': j1, 'B': B,
                }
                self.obs_hist.extend(enc_window[:, -1, :].mean(axis=1).tolist())

                batch_start = batch_end
                batch_idx += 1

        self.mse_all = np.concatenate(self.mse_all)
        self.mae_all = np.concatenate(self.mae_all)
        assert len(self.mse_all) == len(self.test_loader.dataset)
        assert self.cur_step == len(self.test_data) - self.cfg.DATA.PRED_LEN - 1

    def _gain_trajectory(self):
        z = np.concatenate(self.mse_expert['zero'])
        out = {}
        for k, v in self.mse_expert.items():
            e = np.concatenate(v)
            traj = []
            for q in (0.25, 0.5, 0.75, 1.0):
                m = int(len(e) * q)
                dz = z[:m].sum() - e[:m].sum()
                dn = z[:m].sum() + 1e-12
                traj.append(round(dz / dn * 100, 2))
            out[k] = traj
        return out

    def _late30_gain(self):
        n = len(self.mse_all)
        k = int(n * 0.3)
        late = self.mse_all[n - k:]
        base = np.concatenate(self.mse_expert['zero'])[n - k:]
        return (base.mean() - late.mean()) / base.mean() * 100

    def print_results(self):
        os.makedirs(self.cfg.RESULT_DIR, exist_ok=True)
        np.save(os.path.join(self.cfg.RESULT_DIR, 'test_mse_all.npy'), self.mse_all)
        np.save(os.path.join(self.cfg.RESULT_DIR, 'test_mae_all.npy'), self.mae_all)
        np.save(os.path.join(self.cfg.RESULT_DIR, 'test_mse.npy'), np.array(self.mse_all.mean()))
        with open(os.path.join(self.cfg.RESULT_DIR, 'metrics.json'), 'w') as f:
            json.dump({"test_mse": float(self.mse_all.mean()),
                       "test_mae": float(self.mae_all.mean())}, f)
        if self._dw_pred:
            np.savez_compressed(os.path.join(self.cfg.RESULT_DIR, 'windows.npz'),
                                pred=np.concatenate(self._dw_pred), final=np.concatenate(self._dw_final),
                                gt=np.concatenate(self._dw_gt), w=np.array(self._dw_w),
                                gam=np.array(self._dw_gam))
        open(os.path.join(self.cfg.RESULT_DIR, '.done'), 'w').close()
        results = {
            "model": "EPA",
            "listen_final": {k: [round(float(v), 3) for v in self.listen[i]]
                             for i, k in enumerate(self.EK)},
            "trust_weights_mean": {k: {str(int(g)): round(float(self.w_sub[i].mean(axis=1)[j]), 3)
                                       for j, g in enumerate(self.gammas)}
                                   for i, k in enumerate(self.EK)},
            "final_results": {"test_mse": float(self.mse_all.mean()),
                              "test_mae": float(self.mae_all.mean())},
            **({"expert_pure_mse": {k: round(float(np.concatenate(v).mean()), 4) for k, v in self.mse_expert.items()},
                "late30_gain_pct": round(self._late30_gain(), 2),
                "gain_trajectory_25_50_75_100": self._gain_trajectory()}
               if self.mse_expert.get('zero') else {}),
        }
        print(json.dumps(results, indent=2))

def build_adapter(cfg, model, norm_module=None):
    return EPAAdapter(cfg, model, norm_module)
