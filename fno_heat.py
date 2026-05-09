"""
Project 1: Surrogate Modelling of Heat Transfer
           Using a Fourier Neural Operator (FNO)
================================================
What this does:
  - Generates synthetic 2D temperature field data (heat equation)
  - Trains a small FNO that maps boundary conditions -> temperature field
  - Evaluates accuracy and saves visualisation plots

Run:  python fno_heat.py
Output: outputs/ folder with plots + saved model
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import os

# reproducibility
torch.manual_seed(42)
np.random.seed(42)

# config
GRID    = 24
N_TRAIN = 600
N_TEST  = 150
BATCH   = 32
EPOCHS  = 60
LR      = 1e-3
MODES   = 8
WIDTH   = 24
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}  |  Grid: {GRID}x{GRID}  |  Train: {N_TRAIN}  |  Test: {N_TEST}")
os.makedirs("outputs", exist_ok=True)


# ── DATA GENERATION ──────────────────────────────────────────────────────────

def smooth_bc(n):
    x  = np.linspace(0, 1, n)
    bc = sum(np.random.uniform(.2, 1.) * np.sin(k * np.pi * x + np.random.uniform(0, 2*np.pi))
             for k in range(1, 4))
    bc -= bc.min()
    bc /= (bc.max() + 1e-8)
    return bc.astype(np.float32)


def solve_laplace(top, bot, left, right, n=GRID, iters=600):
    T = np.zeros((n, n), dtype=np.float32)
    T[0,:]=top; T[-1,:]=bot; T[:,0]=left; T[:,-1]=right
    for _ in range(iters):
        T[1:-1,1:-1] = .25*(T[:-2,1:-1]+T[2:,1:-1]+T[1:-1,:-2]+T[1:-1,2:])
        T[0,:]=top; T[-1,:]=bot; T[:,0]=left; T[:,-1]=right
    return T


def generate_dataset(n_samples, n=GRID):
    print(f"  Generating {n_samples} samples...", end="", flush=True)
    xs, ys = [], []
    for _ in range(n_samples):
        top, bot   = smooth_bc(n), smooth_bc(n)
        left, right = smooth_bc(n), smooth_bc(n)
        T = solve_laplace(top, bot, left, right, n)
        inp = np.stack([
            np.tile(top[None,:],  (n,1)),
            np.tile(bot[None,:],  (n,1)),
            np.tile(left[:,None], (1,n)),
            np.tile(right[:,None],(1,n)),
        ])
        xs.append(inp)
        ys.append(T[None,:,:])
    print(" done.")
    return (torch.tensor(np.array(xs)),
            torch.tensor(np.array(ys)))


# ── FNO MODEL ────────────────────────────────────────────────────────────────

class SpectralConv2d(nn.Module):
    def __init__(self, c_in, c_out, modes):
        super().__init__()
        self.modes = modes
        s = 1./(c_in*c_out)
        self.w1 = nn.Parameter(s*torch.randn(c_in,c_out,modes,modes,dtype=torch.cfloat))
        self.w2 = nn.Parameter(s*torch.randn(c_in,c_out,modes,modes,dtype=torch.cfloat))

    def forward(self, x):
        B,C,H,W = x.shape
        xf = torch.fft.rfft2(x)
        m  = self.modes
        out_f = torch.zeros(B,self.w1.shape[1],H,W//2+1,
                            device=x.device,dtype=torch.cfloat)
        out_f[:,:,:m,:m]  = torch.einsum("bixy,ioxy->boxy", xf[:,:,:m,:m],  self.w1)
        out_f[:,:,-m:,:m] = torch.einsum("bixy,ioxy->boxy", xf[:,:,-m:,:m], self.w2)
        return torch.fft.irfft2(out_f, s=(H,W))


class FNOBlock(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.spec = SpectralConv2d(width, width, modes)
        self.pw   = nn.Conv2d(width, width, 1)
        self.norm = nn.BatchNorm2d(width)
        self.act  = nn.GELU()

    def forward(self, x):
        return self.act(self.norm(self.spec(x) + self.pw(x)))


class FNO2d(nn.Module):
    def __init__(self, in_ch=4, out_ch=1, width=WIDTH, modes=MODES, n_layers=4):
        super().__init__()
        self.lift   = nn.Conv2d(in_ch, width, 1)
        self.blocks = nn.ModuleList([FNOBlock(width,modes) for _ in range(n_layers)])
        self.proj   = nn.Sequential(
            nn.Conv2d(width, width//2, 1), nn.GELU(),
            nn.Conv2d(width//2, out_ch, 1)
        )

    def forward(self, x):
        x = self.lift(x)
        for b in self.blocks:
            x = b(x)
        return self.proj(x)


# ── TRAINING HELPERS ─────────────────────────────────────────────────────────

def rel_l2(pred, true):
    diff = (pred - true).reshape(pred.shape[0], -1)
    base = true.reshape(true.shape[0], -1)
    e = torch.norm(diff, dim=1)
    n = torch.norm(base, dim=1) + 1e-8
    return (e/n).mean().item()


def train_epoch(model, loader, opt, crit):
    model.train()
    total = 0.
    for xb,yb in loader:
        xb,yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()
        opt.step()
        total += loss.item()*xb.size(0)
    return total/len(loader.dataset)


def eval_epoch(model, loader):
    model.eval()
    errs = []
    with torch.no_grad():
        for xb,yb in loader:
            errs.append(rel_l2(model(xb.to(DEVICE)), yb.to(DEVICE)))
    return float(np.mean(errs))


# ── PLOTS ────────────────────────────────────────────────────────────────────

def plot_predictions(model, Xt, Yt, n=4):
    model.eval()
    with torch.no_grad():
        preds = model(Xt[:n].to(DEVICE)).cpu().numpy()
    trues = Yt[:n].numpy()

    fig, axes = plt.subplots(n, 3, figsize=(11, 3*n))
    fig.suptitle("FNO: Predicted vs True Temperature Field", fontsize=13, y=1.01)

    for i in range(n):
        t, p = trues[i,0], preds[i,0]
        err  = np.abs(t-p)
        vm   = (t.min(), t.max())
        re   = np.linalg.norm(t-p)/(np.linalg.norm(t)+1e-8)

        for ax,img,ttl,cm in zip(
                axes[i],
                [t, p, err],
                [f"Ground Truth #{i+1}", "FNO Prediction", f"Error (rel L2={re:.3f})"],
                ["hot","hot","RdYlGn_r"]):
            kw = dict(vmin=vm[0],vmax=vm[1]) if cm=="hot" else {}
            im = ax.imshow(img, cmap=cm, **kw)
            ax.set_title(ttl, fontsize=9)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=.046)

    plt.tight_layout()
    plt.savefig("outputs/fno_predictions.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("  Saved: outputs/fno_predictions.png")


def plot_curves(losses, errors):
    fig,(a,b) = plt.subplots(1,2,figsize=(11,4))
    a.plot(losses, "steelblue")
    a.set_title("Training Loss (MSE)")
    a.set_yscale("log")
    a.set_xlabel("Epoch")
    a.grid(alpha=.3)
    b.plot([e*100 for e in errors], "coral")
    b.set_title("Test Relative L2 Error (%)")
    b.set_xlabel("Epoch")
    b.set_ylabel("%")
    b.grid(alpha=.3)
    b.axhline(10, color="red",   ls="--", alpha=.5, label="10%")
    b.axhline(5,  color="green", ls="--", alpha=.5, label="5%")
    b.legend()
    plt.suptitle("FNO Training Progress", fontsize=12)
    plt.tight_layout()
    plt.savefig("outputs/fno_training_curve.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("  Saved: outputs/fno_training_curve.png")


def plot_mode_ablation(Xt, Yt):
    """Train small fresh models per mode count and compare accuracy."""
    import torch.optim as optim
    X_tr2, Y_tr2 = generate_dataset(200)
    tr2 = DataLoader(TensorDataset(X_tr2,Y_tr2), batch_size=32, shuffle=True)
    te  = DataLoader(TensorDataset(Xt,Yt),        batch_size=32)
    results = {}
    for m in [2, 4, 6, 8]:
        mm   = FNO2d(modes=m, width=16).to(DEVICE)
        mopt = optim.Adam(mm.parameters(), lr=1e-3)
        mcrit = nn.MSELoss()
        for _ in range(15):
            train_epoch(mm, tr2, mopt, mcrit)
        results[m] = eval_epoch(mm, te)*100
        print(f"    modes={m}  err={results[m]:.1f}%")
    plt.figure(figsize=(7,4))
    plt.bar(list(results.keys()), list(results.values()), color="steelblue", alpha=.8)
    plt.xlabel("Fourier Modes Kept"); plt.ylabel("Relative L2 Error (%)")
    plt.title("Effect of Fourier Mode Count on Accuracy")
    plt.grid(axis="y", alpha=.3)
    for k,v in results.items(): plt.text(k, v+0.1, f"{v:.1f}%", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("outputs/fno_mode_ablation.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("  Saved: outputs/fno_mode_ablation.png")


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("\n[1/4] Generating data...")
    X_tr, Y_tr = generate_dataset(N_TRAIN)
    X_te, Y_te = generate_dataset(N_TEST)
    tr_loader = DataLoader(TensorDataset(X_tr,Y_tr), batch_size=BATCH, shuffle=True)
    te_loader = DataLoader(TensorDataset(X_te,Y_te), batch_size=BATCH)

    print("\n[2/4] Building model...")
    model = FNO2d().to(DEVICE)
    opt   = optim.Adam(model.parameters(), lr=LR)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit  = nn.MSELoss()
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\n[3/4] Training for {EPOCHS} epochs...")
    losses, errors = [], []
    for ep in range(1, EPOCHS+1):
        l = train_epoch(model, tr_loader, opt, crit)
        e = eval_epoch(model, te_loader)
        sched.step()
        losses.append(l)
        errors.append(e)
        if ep % 10 == 0 or ep == 1:
            print(f"  Epoch {ep:3d}/{EPOCHS}  loss={l:.5f}  test-err={e*100:.2f}%")

    print(f"\n  Final test error: {errors[-1]*100:.2f}%  (best: {min(errors)*100:.2f}%)")

    print("\n[4/4] Saving model and plots...")
    torch.save(model.state_dict(), "outputs/fno_model.pth")
    print("  Saved: outputs/fno_model.pth")
    plot_predictions(model, X_te, Y_te)
    plot_curves(losses, errors)
    plot_mode_ablation(X_te, Y_te)
    print("\nAll done! Open the outputs/ folder to see the plots.")


if __name__ == "__main__":
    main()
