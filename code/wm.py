"""wm.py - world models on simulated physics / synthetic video, first-pass convergence check (S).

    python p3/wm.py --model delan      # delan meshgraphnets slotformer leworldmodel
All data are generated here with a fixed seed (777, the same for every model seed); registry 14.15 allows
Gymnasium / MuJoCo-style roll-outs for physics and synthetic video for the S check.
- delan (Deep Lagrangian Networks, Lutter et al. 2019): 2-link planar arm (analytic M, C, g), random torques at
  100 Hz. Network: L(q) lower-triangular (softplus diagonal) and V(q); inverse dynamics from the Euler-Lagrange
  equation by autograd. Metric: test torque MSE. Reference: ridge regression on [q, qd, qdd, sin q, cos q].
- meshgraphnets (Pfaff et al. 2021): 2D cloth = 8 x 8 mass-spring grid, top row pinned, gravity + random wind;
  encode-process-decode GNN (6 message-passing steps, residual) predicting accelerations, trained one-step with
  noise injection. Metric: 20-step roll-out position RMSE. Reference: constant velocity.
- slotformer (Wu et al. 2023): 32 x 32 videos of 3 coloured bouncing balls. (1) slot-attention video autoencoder
  (4 slots, SAVi-style slot propagation, spatial-broadcast decoder), (2) a transformer over the slots of 4 past
  frames predicting the next slots, frozen (1). Metric: 5-step roll-out pixel MSE. Reference: copying the last frame.
- leworldmodel (LeWorldModel / JEPA world model, 2026): 32 x 32 renders of an actuated point mass, CNN encoder,
  action-conditioned latent predictor, prediction loss + variance-covariance regulariser against collapse
  (Workshop stand-in for SIGReg). Metric: 5-step latent prediction error / error of "no change" (ratio).
  Reference: 1.0 (no change); a collapsed latent (variance < 1e-3) fails.
Pass: training loss decreased and the metric better than the reference.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import finish, loss_decreased, make_run, seed  # noqa: E402

NOTES = {k: v.strip() for k, v in (
    ("delan", "Deep Lagrangian Networks (Lutter et al. 2019): structured inverse dynamics, 2-link arm"),
    ("meshgraphnets", "MeshGraphNets (Pfaff et al. 2021): mass-spring cloth, 6-step message passing, noise 0.003"),
    ("slotformer", "SlotFormer (Wu et al. 2023): slot-attention video AE + slot transformer dynamics, bouncing balls"),
    ("leworldmodel", "LeWorldModel-style JEPA latent world model: point mass renders, action-conditioned predictor, "
                     "VC regulariser (Workshop stand-in for SIGReg)"))}


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


# ------------------------------------------------------------------ DeLaN
def arm_dynamics(q, qd, tau, m=(1.0, 1.0), l=(1.0, 1.0)):
    m1, m2 = m
    l1, l2 = l
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    M = np.array([[(m1 + m2) * l1 ** 2 + m2 * l2 ** 2 + 2 * m2 * l1 * l2 * c2, m2 * l2 ** 2 + m2 * l1 * l2 * c2],
                  [m2 * l2 ** 2 + m2 * l1 * l2 * c2, m2 * l2 ** 2]]) / 3
    C = np.array([-m2 * l1 * l2 * s2 * (2 * qd[0] * qd[1] + qd[1] ** 2), m2 * l1 * l2 * s2 * qd[0] ** 2]) / 3
    g = 9.81 * np.array([(m1 / 2 + m2) * l1 * np.cos(q[0]) + m2 * l2 / 2 * np.cos(q[0] + q[1]),
                         m2 * l2 / 2 * np.cos(q[0] + q[1])])
    return np.linalg.solve(M, tau - C - g)


def arm_data(rng, n_traj, T=200, dt=0.01):
    X, Y = [], []
    for _ in range(n_traj):
        q, qd = rng.uniform(-np.pi, np.pi, 2), np.zeros(2)
        tau0 = rng.normal(0, 6, 2)
        for t in range(T):
            tau = tau0 + 4 * np.sin(2 * np.pi * t * dt * rng.uniform(0.3, 1.5, 2)) + rng.normal(0, 0.5, 2)
            qdd = arm_dynamics(q, qd, tau)
            X.append(np.concatenate([q, qd, qdd]))
            Y.append(tau)
            qd = np.clip(qd + qdd * dt, -8, 8)
            q = q + qd * dt
    return np.array(X, np.float32), np.array(Y, np.float32)


class DeLaN(nn.Module):
    def __init__(self, n=2, h=64):
        super().__init__()
        self.n = n
        self.body = mlp(2 * n, h, h, 2)
        self.ld, self.lo, self.v = nn.Linear(h, n), nn.Linear(h, n * (n - 1) // 2), nn.Linear(h, 1)

    def mass(self, q):
        h = self.body(torch.cat([q.sin(), q.cos()], 1))
        L = torch.zeros(len(q), self.n, self.n, device=q.device)
        i, j = torch.tril_indices(self.n, self.n, -1)
        L[:, i, j] = self.lo(h)
        L = L + torch.diag_embed(F.softplus(self.ld(h)) + 1e-3)
        return L @ L.transpose(1, 2), self.v(h)[:, 0]

    def forward(self, q, qd, qdd):
        q = q.requires_grad_(True)
        M, V = self.mass(q)
        Mqd = (M @ qd[..., None])[..., 0]
        # C(q, qd) qd = dM/dt qd - 1/2 d(qd^T M qd)/dq ;  dM/dt qd = (d(M qd)/dq) qd
        dMqd = torch.stack([torch.autograd.grad(Mqd[:, k].sum(), q, create_graph=True)[0] for k in range(self.n)], 1)
        ke = 0.5 * (qd * Mqd).sum(1)
        dke = torch.autograd.grad(ke.sum(), q, create_graph=True)[0]
        dV = torch.autograd.grad(V.sum(), q, create_graph=True)[0]
        return (M @ qdd[..., None])[..., 0] + (dMqd @ qd[..., None])[..., 0] - dke + dV


# ------------------------------------------------------------------ cloth
def cloth_setup(n=8, rest=0.1):
    idx = np.arange(n * n).reshape(n, n)
    e = []
    for (a, b) in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for i in range(n):
            for j in range(n):
                ii, jj = i + a, j + b
                if 0 <= ii < n and 0 <= jj < n:
                    e.append((idx[i, j], idx[ii, jj]))
    e = np.array(e)
    pos0 = np.stack(np.meshgrid(np.arange(n) * rest, -np.arange(n) * rest), -1).reshape(-1, 2)
    pos0 = pos0[:, [0, 1]]
    L0 = np.linalg.norm(pos0[e[:, 0]] - pos0[e[:, 1]], axis=1)
    pinned = np.zeros(n * n, bool)
    pinned[idx[0]] = True
    return e, pos0, L0, pinned


def cloth_sim(rng, n_traj, T=60, dt=0.01, k=400.0):
    e, pos0, L0, pinned = cloth_setup()
    trajs = []
    for _ in range(n_traj):
        x, v = pos0.copy(), np.zeros_like(pos0)
        wind = rng.normal(0, 3, 2)
        seq = [x.copy()]
        for t in range(T):
            d = x[e[:, 1]] - x[e[:, 0]]
            ln = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
            f = k * (ln - L0[:, None]) * d / ln
            F_ = np.zeros_like(x)
            np.add.at(F_, e[:, 0], f)
            np.add.at(F_, e[:, 1], -f)
            acc = F_ + np.array([0, -9.81]) + wind * (1 + 0.5 * np.sin(t * 0.2)) - 2.0 * v
            acc[pinned] = 0
            v = v + acc * dt
            x = x + v * dt
            seq.append(x.copy())
        trajs.append(np.array(seq, np.float32))
    return np.stack(trajs), e, pinned


class GNN(nn.Module):
    def __init__(self, h=128, steps=6):
        super().__init__()
        self.ne, self.ee = mlp(2 + 1, h, h), mlp(3, h, h)
        self.edge = nn.ModuleList([mlp(3 * h, h, h) for _ in range(steps)])
        self.node = nn.ModuleList([mlp(2 * h, h, h) for _ in range(steps)])
        self.dec = mlp(h, h, 2)

    def forward(self, x, v, e, pinned):
        """x, v [B, N, 2]; e [E, 2] (both directions added); -> acceleration [B, N, 2] (normalised)."""
        s, r = e[:, 0], e[:, 1]
        d = x[:, r] - x[:, s]
        hn = self.ne(torch.cat([v, pinned[None, :, None].float().expand(len(x), -1, 1)], 2))
        he = self.ee(torch.cat([d, d.norm(dim=2, keepdim=True)], 2))
        for fe, fn in zip(self.edge, self.node):
            he = he + fe(torch.cat([he, hn[:, s], hn[:, r]], 2))
            agg = torch.zeros_like(hn).index_add_(1, r, he)
            hn = hn + fn(torch.cat([hn, agg], 2))
        return self.dec(hn)


# ------------------------------------------------------------------ bouncing balls / point mass videos
COLORS = np.array([[1, 0.2, 0.2], [0.2, 1, 0.2], [0.3, 0.4, 1.0]], np.float32)


def balls_video(rng, n, T, S=32, r=3.0):
    yy, xx = np.mgrid[0:S, 0:S]
    out = np.zeros((n, T, 3, S, S), np.float32)
    for i in range(n):
        p = rng.uniform(r, S - r, (3, 2))
        v = rng.uniform(-1.2, 1.2, (3, 2))
        for t in range(T):
            img = np.zeros((3, S, S), np.float32)
            for k in range(3):
                m = ((xx - p[k, 0]) ** 2 + (yy - p[k, 1]) ** 2) <= r * r
                img[:, m] = COLORS[k][:, None]
            out[i, t] = img
            p = p + v
            for d in range(2):
                hit = (p[:, d] < r) | (p[:, d] > S - r)
                v[hit, d] *= -1
                p[:, d] = np.clip(p[:, d], r, S - r)
    return out


def pointmass(rng, n, T, S=32):
    yy, xx = np.mgrid[0:S, 0:S]
    imgs = np.zeros((n, T, 1, S, S), np.float32)
    acts = rng.uniform(-1, 1, (n, T, 2)).astype(np.float32)
    for i in range(n):
        p, v = rng.uniform(6, S - 6, 2), np.zeros(2)
        for t in range(T):
            imgs[i, t, 0] = np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / 8)
            v = 0.8 * v + acts[i, t] * 0.8
            p = np.clip(p + v, 3, S - 3)
    return imgs, acts


class SlotAE(nn.Module):
    def __init__(self, k=4, d=64, S=32):
        super().__init__()
        self.k, self.d, self.S = k, d, S
        self.enc = nn.Sequential(nn.Conv2d(3, d, 5, 1, 2), nn.ReLU(), nn.Conv2d(d, d, 5, 1, 2), nn.ReLU(),
                                 nn.Conv2d(d, d, 5, 1, 2))
        self.pos = nn.Parameter(torch.randn(1, S * S, d) * 0.02)
        self.norm_in, self.norm_s = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kp, self.vp = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.gru = nn.GRUCell(d, d)
        self.mu = nn.Parameter(torch.randn(1, k, d) * 0.1)
        self.pred = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True)          # slot propagation
        self.dec = nn.Sequential(nn.Conv2d(d + 2, d, 5, 1, 2), nn.ReLU(), nn.Conv2d(d, d, 5, 1, 2), nn.ReLU(),
                                 nn.Conv2d(d, 4, 3, 1, 1))
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, S), torch.linspace(-1, 1, S), indexing="ij")
        self.register_buffer("grid", torch.stack([xs, ys])[None])

    def attend(self, img, slots, iters=2):
        f = self.norm_in(self.enc(img).flatten(2).transpose(1, 2) + self.pos)
        k, v = self.kp(f), self.vp(f)
        for _ in range(iters):
            a = torch.softmax(self.q(self.norm_s(slots)) @ k.transpose(1, 2) / self.d ** 0.5, 1) + 1e-8
            a = a / a.sum(2, keepdim=True)
            u = a @ v
            slots = self.gru(u.reshape(-1, self.d), slots.reshape(-1, self.d)).view_as(slots)
        return slots

    def decode(self, slots):
        n, k, d = slots.shape
        x = slots.reshape(n * k, d, 1, 1).expand(-1, -1, self.S, self.S)
        out = self.dec(torch.cat([x, self.grid.expand(n * k, -1, -1, -1)], 1)).view(n, k, 4, self.S, self.S)
        rgb, m = torch.sigmoid(out[:, :, :3]), torch.softmax(out[:, :, 3:], 1)
        return (rgb * m).sum(1)

    def video(self, vid):
        slots, out = self.mu.expand(len(vid), -1, -1), []
        for t in range(vid.shape[1]):
            slots = self.attend(vid[:, t], slots)
            out.append(slots)
            slots = self.pred(slots)
        return torch.stack(out, 1)                                              # N T K D


def vc_reg(z):
    z = z - z.mean(0)
    std = (z.var(0) + 1e-4).sqrt()
    c = (z.T @ z) / (len(z) - 1)
    off = (c.pow(2).sum() - c.diagonal().pow(2).sum()) / z.shape[1]
    return F.relu(1 - std).mean() + 0.04 * off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    data_rng = np.random.default_rng(777)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    run = make_run(f"wm_{m}", "WM_A", "S-train", a.max_min)
    notes = NOTES[m]
    step = 0
    if m == "delan":
        Xtr, Ytr = arm_data(data_rng, 60)
        Xte, Yte = arm_data(data_rng, 15)
        feat = lambda X: np.concatenate([X, np.sin(X[:, :2]), np.cos(X[:, :2])], 1)          # noqa: E731
        A, B = feat(Xtr), feat(Xte)
        mu, sd = A.mean(0), A.std(0) + 1e-6
        Aw = np.c_[(A - mu) / sd, np.ones(len(A))]
        w = np.linalg.solve(Aw.T @ Aw + 1e-3 * np.eye(Aw.shape[1]), Aw.T @ Ytr)
        ref = float(((np.c_[(B - mu) / sd, np.ones(len(B))] @ w - Yte) ** 2).mean())
        net = DeLaN().to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        xt, yt = torch.from_numpy(Xtr).to(dev), torch.from_numpy(Ytr).to(dev)
        for step in range(a.steps):
            i = torch.from_numpy(rng.choice(len(xt), 512)).to(dev)
            x = xt[i]
            loss = F.mse_loss(net(x[:, :2].clone(), x[:, 2:4], x[:, 4:]), yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        xe = torch.from_numpy(Xte).to(dev)
        pred = torch.cat([net(xe[j:j + 2048, :2].clone(), xe[j:j + 2048, 2:4], xe[j:j + 2048, 4:]).detach()
                          for j in range(0, len(xe), 2048)])
        val = float(((pred.cpu().numpy() - Yte) ** 2).mean())
        metric, better = "test torque MSE (N m)^2", val < ref
        notes += f"; {len(Xtr)} train / {len(Xte)} test samples; reference = ridge regression"
    elif m == "meshgraphnets":
        tr, e, pinned = cloth_sim(data_rng, 40)
        te, _, _ = cloth_sim(data_rng, 10)
        e2 = torch.from_numpy(np.concatenate([e, e[:, ::-1]])).long().to(dev)
        pin = torch.from_numpy(pinned).to(dev)
        X = torch.from_numpy(tr).to(dev)                                         # B T N 2
        acc_all = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
        a_sd = acc_all.std() + 1e-8
        net = GNN().to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        for step in range(a.steps):
            b = torch.from_numpy(rng.choice(len(X), 16)).to(dev)
            t = torch.from_numpy(rng.integers(1, X.shape[1] - 1, 16)).to(dev)
            x0, x1, x2 = X[b, t - 1], X[b, t], X[b, t + 1]
            noise = torch.randn_like(x1) * 0.003 * (~pin)[None, :, None]
            x1n = x1 + noise
            v = x1n - x0
            target = (x2 - 2 * x1n + x0) / a_sd
            loss = (((net(x1n, v, e2, pin) - target) ** 2).sum(2) * (~pin)[None]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        Y = torch.from_numpy(te).to(dev)
        with torch.no_grad():
            x0, x1 = Y[:, 9], Y[:, 10]
            cv0, cv1 = x0.clone(), x1.clone()
            err, err_cv = [], []
            for k in range(20):
                acc = net(x1, x1 - x0, e2, pin) * a_sd * (~pin)[None, :, None]
                x2 = 2 * x1 - x0 + acc
                x0, x1 = x1, x2
                cv2 = 2 * cv1 - cv0
                cv0, cv1 = cv1, cv2
                gt = Y[:, 11 + k]
                err.append(((x1 - gt) ** 2).sum(2).mean().sqrt().item())
                err_cv.append(((cv1 - gt) ** 2).sum(2).mean().sqrt().item())
        val, ref = float(np.mean(err)), float(np.mean(err_cv))
        metric, better = "20-step roll-out position RMSE", val < ref
        notes += f"; 40 train / 10 test trajectories, 64 nodes, {len(e)} springs"
    elif m == "slotformer":
        tr = torch.from_numpy(balls_video(data_rng, 600, 10)).to(dev)
        te = torch.from_numpy(balls_video(data_rng, 64, 10)).to(dev)
        ae = SlotAE().to(dev)
        opt = torch.optim.Adam(ae.parameters(), 4e-4)
        half = a.steps // 2
        for step in range(half):
            v = tr[torch.from_numpy(rng.choice(len(tr), 16)).to(dev), :6]
            sl = ae.video(v)
            rec = ae.decode(sl.flatten(0, 1)).view_as(v)
            loss = F.mse_loss(rec, v)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss_ae=loss.item())
        ae.eval()
        for p in ae.parameters():
            p.requires_grad_(False)
        dyn = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 256, 0.0, batch_first=True), 3).to(dev)
        tpos = nn.Parameter(torch.randn(1, 4, 1, 64, device=dev) * 0.02)
        opt = torch.optim.Adam(list(dyn.parameters()) + [tpos], 4e-4)

        def predict(hist):                                                       # hist N 4 K D -> next N K D
            n, T_, K, D = hist.shape
            h = dyn((hist + tpos).reshape(n, T_ * K, D))
            return h[:, -K:]
        with torch.no_grad():
            slots_tr = torch.cat([ae.video(tr[j:j + 64]) for j in range(0, len(tr), 64)])     # N 10 K D
        for k in range(half):
            i = torch.from_numpy(rng.choice(len(slots_tr), 32)).to(dev)
            t0 = int(rng.integers(0, 10 - 5))
            loss = F.mse_loss(predict(slots_tr[i, t0:t0 + 4]), slots_tr[i, t0 + 4])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if k % 25 == 0:
                run.log(half + k, loss=loss.item())
            if run.out_of_time():
                break
        step = half + k
        with torch.no_grad():
            st = ae.video(te[:, :5])
            hist = st[:, 1:5]
            err, err_c = [], []
            for k in range(5):
                nxt = predict(hist)
                hist = torch.cat([hist[:, 1:], nxt[:, None]], 1)
                img = ae.decode(nxt)
                err.append(F.mse_loss(img, te[:, 5 + k]).item())
                err_c.append(F.mse_loss(te[:, 4], te[:, 5 + k]).item())
        val, ref = float(np.mean(err)), float(np.mean(err_c))
        metric, better = "5-step roll-out pixel MSE", val < ref
        notes += "; 600 train / 64 test videos of 10 frames, 4 slots; the S loss rule is applied to the dynamics stage"
    else:                                                                        # leworldmodel
        imgs, acts = pointmass(data_rng, 800, 12)
        ti, ta = pointmass(data_rng, 100, 12)
        I, A = torch.from_numpy(imgs).to(dev), torch.from_numpy(acts).to(dev)
        enc = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
                            nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 16, 32)).to(dev)
        pred = mlp(32 + 2, 128, 32).to(dev)
        opt = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), 1e-3)
        for step in range(a.steps):
            i = torch.from_numpy(rng.choice(len(I), a.bs)).to(dev)
            t = int(rng.integers(0, 11))
            z0, z1 = enc(I[i, t]), enc(I[i, t + 1])
            loss = F.mse_loss(z0 + pred(torch.cat([z0, A[i, t]], 1)), z1) + vc_reg(z0) + vc_reg(z1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        with torch.no_grad():
            TI, TA = torch.from_numpy(ti).to(dev), torch.from_numpy(ta).to(dev)
            z = enc(TI[:, 0])
            zt = enc(TI[:, 5])
            zh = z.clone()
            for k in range(5):
                zh = zh + pred(torch.cat([zh, TA[:, k]], 1))
            e_pred = ((zh - zt) ** 2).sum(1).mean().item()
            e_none = ((z - zt) ** 2).sum(1).mean().item()
            var = enc(TI[:, :].flatten(0, 1)).var(0).mean().item()
        val, ref = e_pred / max(e_none, 1e-9), 1.0
        metric, better = "5-step latent error / no-change error", (val < ref) and var > 1e-3
        notes += f"; latent variance {var:.4f} (collapse check > 1e-3); 800 train / 100 test sequences"
    conv = loss_decreased(run)
    ok = conv and better
    reason = "converged, better than the reference" if ok else ("no loss decrease" if not conv else
                                                                "not better than the reference")
    finish(run, "pass" if ok else "fail", reason, metric, val, ref, notes + f"; {step + 1} steps")


if __name__ == "__main__":
    main()
