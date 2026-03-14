import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from collections import defaultdict
import json, os, math, time
from tqdm import tqdm

#Only for colab
# from google.colab import drive
# drive.mount('/content/drive')
d_model      = 2561,
CFG = dict(
    vocab_size   = 50257,
    d_model      = d_model,
    n_heads      = 4,
    n_layers     = 6,
    d_ff         = 1024,
    max_seq_len  = 256,
    dropout      = 0.1,

    batch_size   = 32,
    lr           = 3e-4,
    max_steps    = 8000,
    grad_clip    = 1.0,
    warmup_steps = 200,

    measure_every    = [500 * i for i in range(8000 // 500 + 1)],
    measure_batches  = 20,
    val_loss_batches = 50,           # batches used for val loss estimate
    topk_components  = [4, 8, 16, 32],

    # TWO-NN intrinsic dim: subsample tokens to keep it fast
    twonn_subsample = 512,

    device   = "cuda" if torch.cuda.is_available() else "cpu",
    seed     = 42,
    save_dir = f"Rank{d_model}",
)

os.makedirs(CFG["save_dir"], exist_ok=True) # type: ignore
torch.manual_seed(CFG["seed"])

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg["d_model"] % cfg["n_heads"] == 0
        self.n_heads = cfg["n_heads"]
        self.d_head  = cfg["d_model"] // cfg["n_heads"]
        self.qkv  = nn.Linear(cfg["d_model"], 3 * cfg["d_model"], bias=False)
        self.proj = nn.Linear(cfg["d_model"], cfg["d_model"], bias=False)
        self.drop = nn.Dropout(cfg["dropout"])
        self.register_buffer("mask", torch.tril(torch.ones(cfg["max_seq_len"], cfg["max_seq_len"])))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        def split_heads(t): return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        att = self.drop(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(out))

class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg["d_model"], cfg["d_ff"]),
            nn.GELU(),
            nn.Linear(cfg["d_ff"], cfg["d_model"]),
            nn.Dropout(cfg["dropout"]),
        )
    def forward(self, x): return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg["d_model"])
        self.ln2 = nn.LayerNorm(cfg["d_model"])
        self.attn = CausalSelfAttention(cfg)
        self.mlp  = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

    def forward_with_residual_info(self, x):
        """
        Returns (x_out, total_delta) so we can measure how much the block
        contributes relative to the residual stream.
        total_delta = attn_delta + mlp_delta
        """
        attn_delta   = self.attn(self.ln1(x))
        x_after_attn = x + attn_delta
        mlp_delta    = self.mlp(self.ln2(x_after_attn))
        x_out        = x_after_attn + mlp_delta
        return x_out, (attn_delta + mlp_delta)

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
        self.pos_emb = nn.Embedding(cfg["max_seq_len"], cfg["d_model"])
        self.drop    = nn.Dropout(cfg["dropout"])
        self.blocks  = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.ln_f    = nn.LayerNorm(cfg["d_model"])
        self.head    = nn.Linear(cfg["d_model"], cfg["vocab_size"], bias=False)
        self.tok_emb.weight = self.head.weight
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos  = torch.arange(T, device=idx.device)
        x    = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        x      = self.ln_f(x)
        logits = self.head(x)
        loss   = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def get_hidden_states_with_deltas(self, idx):
        """
        Returns:
          hidden_states : list len=n_layers+1, each (B,T,d)  [embed, after-L1, ..., after-Ln]
          block_deltas  : list len=n_layers,   each (B,T,d)  total residual added per block
        """
        B, T = idx.shape
        pos  = torch.arange(T, device=idx.device)
        x    = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        hidden_states = [x.detach()]
        block_deltas  = []
        for block in self.blocks:
            x_out, delta = block.forward_with_residual_info(x)
            hidden_states.append(x_out.detach())
            block_deltas.append(delta.detach())
            x = x_out
        return hidden_states, block_deltas

def load_data(cfg):
    from transformers import GPT2TokenizerFast
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    dataset   = load_dataset("wikitext", "wikitext-2-raw-v1")
    tokenized = dataset.map(
        lambda ex: tokenizer(ex["text"], truncation=False, return_attention_mask=False),
        batched=True, remove_columns=["text"]
    )

    def chunk(examples):
        all_ids = []
        for ids in examples["input_ids"]:
            all_ids.extend(ids)
        T = cfg["max_seq_len"] + 1
        return {"input_ids": [all_ids[i:i+T] for i in range(0, len(all_ids) - T, T)]}

    chunked = tokenized.map(chunk, batched=True, remove_columns=["input_ids"])

    class TextDataset(Dataset):
        def __init__(self, data): self.data = data
        def __len__(self): return len(self.data)
        def __getitem__(self, i):
            ids = torch.tensor(self.data[i]["input_ids"], dtype=torch.long)
            return ids[:-1], ids[1:]

    train_ds = TextDataset(chunked["train"])
    val_ds   = TextDataset(chunked["validation"])
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,  pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"], shuffle=False, pin_memory=True, drop_last=True)
    return train_loader, val_loader

def effective_rank(X: torch.Tensor) -> float:
    X = X - X.mean(dim=0, keepdim=True)
    _, S, _ = torch.linalg.svd(X, full_matrices=False)
    S = S[S > 1e-10]
    p = S / S.sum()
    return math.exp(-(p * torch.log(p)).sum().item())

def stable_rank(X: torch.Tensor) -> float:
    X = X - X.mean(dim=0, keepdim=True)
    _, S, _ = torch.linalg.svd(X, full_matrices=False)
    fro_sq  = (S ** 2).sum().item()
    spec_sq = (S[0] ** 2).item()
    return fro_sq / spec_sq if spec_sq > 0 else 0.0

def participation_ratio(X: torch.Tensor) -> float:
    """PR = (sum s_i^2)^2 / sum s_i^4  — sensitive to spectral dominance."""
    X = X - X.mean(dim=0, keepdim=True)
    _, S, _ = torch.linalg.svd(X, full_matrices=False)
    s2  = (S ** 2)
    num = s2.sum().item() ** 2
    den = (s2 ** 2).sum().item()
    return num / den if den > 0 else 0.0

def variance_explained_topk(X: torch.Tensor, ks) -> dict:
    X = X - X.mean(dim=0, keepdim=True)
    _, S, _ = torch.linalg.svd(X, full_matrices=False)
    total = (S ** 2).sum().item()
    return {k: ((S[:min(k, len(S))] ** 2).sum().item() / total) if total > 0 else 0.0 for k in ks}

def singular_value_spectrum(X: torch.Tensor) -> np.ndarray:
    X = X - X.mean(dim=0, keepdim=True)
    _, S, _ = torch.linalg.svd(X, full_matrices=False)
    S = S.cpu().numpy()
    return S / S.sum() if S.sum() > 0 else S

def token_cosine_similarity(X: torch.Tensor) -> tuple:
    """
    Mean and std of all pairwise cosine similarities among tokens.
    High mean  →  representations are collapsed / redundant.
    X : (N, d), subsampled to 512 for speed.
    """
    N = X.shape[0]
    if N > 512:
        X = X[torch.randperm(N)[:512]]
    X = F.normalize(X.float(), dim=-1)
    sim  = X @ X.T
    mask = ~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
    vals = sim[mask]
    return vals.mean().item(), vals.std().item()

def twonn_intrinsic_dim(X: torch.Tensor, subsample: int = 512) -> float:
    """
    TWO-NN intrinsic dimensionality estimator (Facco et al., 2017).
    id = 1 / mean(log(r2/r1))  where r1, r2 are 1st and 2nd NN distances.
    Low value  →  representations live on a low-dim manifold (collapsed).
    """
    X = X.float()
    N = X.shape[0]
    if N > subsample:
        X = X[torch.randperm(N)[:subsample]]
        N = subsample

    dist2 = torch.cdist(X, X, p=2)
    dist2.fill_diagonal_(float("inf"))
    topk = dist2.topk(2, dim=1, largest=False)
    r1   = topk.values[:, 0].clamp(min=1e-12)
    r2   = topk.values[:, 1].clamp(min=1e-12)
    mu   = (r2 / r1).cpu().float().numpy()
    mu   = mu[mu > 1.0]
    if len(mu) < 10:
        return float("nan")
    return 1.0 / float(np.mean(np.log(mu)))

def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Linear CKA in [0,1].  1 = identical representations.
    CKA = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    Subsampled to 512 tokens.
    """
    N = X.shape[0]
    if N > 512:
        idx = torch.randperm(N)[:512]
        X, Y = X[idx], Y[idx]
    X = (X - X.mean(0)).float()
    Y = (Y - Y.mean(0)).float()
    num = (X.T @ Y).pow(2).sum()
    den = torch.sqrt((X.T @ X).pow(2).sum() * (Y.T @ Y).pow(2).sum())
    return (num / den).item() if den > 0 else 0.0

def layer_cosine_sim(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Mean token-level cosine similarity between two (N,d) activation matrices."""
    return (F.normalize(X.float(), dim=-1) * F.normalize(Y.float(), dim=-1)).sum(-1).mean().item()

def residual_contribution_ratio(x_in: torch.Tensor, delta: torch.Tensor) -> float:
    """
    ||delta||_F / ||x_in + delta||_F
    ≈ 0  →  block barely changes the stream (residual dominates).
    ≈ 1  →  block output dominates over the passthrough.
    This directly shows whether the residual connection is load-bearing.
    """
    num = delta.float().norm().item()
    den = (x_in.float() + delta.float()).norm().item()
    return num / den if den > 0 else 0.0

@torch.no_grad()
def evaluate_val_loss(model, val_loader, cfg) -> float:
    model.eval()
    device = cfg["device"]
    losses = []
    for i, (x, y) in enumerate(val_loader):
        if i >= cfg["val_loss_batches"]: break
        _, loss = model(x.to(device), y.to(device))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))

@torch.no_grad()
def measure_all(model, val_loader, cfg):
    """
    Returns:
      layer_results  : dict[layer_idx] → per-layer metrics
      inter_results  : dict[gap_idx]   → inter-layer metrics (gap=0 means L0→L1)
    """
    model.eval()
    device   = cfg["device"]
    n_layers = cfg["n_layers"]

    acc       = defaultdict(lambda: defaultdict(list))
    inter_acc = defaultdict(lambda: defaultdict(list))

    for i, (x, _) in enumerate(val_loader):
        if i >= cfg["measure_batches"]: break
        x = x.to(device)
        hidden_states, block_deltas = model.get_hidden_states_with_deltas(x)

        # ── per-layer ────────────────────────────────────────
        for layer_idx, H in enumerate(hidden_states):
            B, T, d = H.shape
            X = H.reshape(B * T, d).float()

            acc[layer_idx]["eff_rank"].append(effective_rank(X))
            acc[layer_idx]["stable_rank"].append(stable_rank(X))
            acc[layer_idx]["part_ratio"].append(participation_ratio(X))

            ve = variance_explained_topk(X, cfg["topk_components"])
            for k, v in ve.items():
                acc[layer_idx][f"ve_{k}"].append(v)

            acc[layer_idx]["sv_spectrum"].append(singular_value_spectrum(X))

            cs_mean, cs_std = token_cosine_similarity(X)
            acc[layer_idx]["cos_sim_mean"].append(cs_mean)
            acc[layer_idx]["cos_sim_std"].append(cs_std)
            acc[layer_idx]["twonn_id"].append(twonn_intrinsic_dim(X, cfg["twonn_subsample"]))

        # ── inter-layer (gap = index of the lower layer) ─────
        for gap in range(n_layers):
            X_l   = hidden_states[gap].reshape(-1, hidden_states[gap].shape[-1]).float()
            X_l1  = hidden_states[gap + 1].reshape(-1, hidden_states[gap + 1].shape[-1]).float()
            delta = block_deltas[gap].reshape(-1, block_deltas[gap].shape[-1]).float()

            inter_acc[gap]["cka"].append(linear_cka(X_l, X_l1))
            inter_acc[gap]["cosine_sim"].append(layer_cosine_sim(X_l, X_l1))
            inter_acc[gap]["residual_ratio"].append(residual_contribution_ratio(X_l, delta))

    # ── average ──────────────────────────────────────────────
    layer_results = {}
    for li in range(n_layers + 1):
        a = acc[li]
        valid_id = [v for v in a["twonn_id"] if not math.isnan(v)]
        layer_results[li] = {
            "effective_rank": float(np.mean(a["eff_rank"])),
            "stable_rank":    float(np.mean(a["stable_rank"])),
            "part_ratio":     float(np.mean(a["part_ratio"])),
            "var_explained":  {k: float(np.mean(a[f"ve_{k}"])) for k in cfg["topk_components"]},
            "sv_spectrum":    np.mean(np.stack(a["sv_spectrum"]), axis=0).tolist(),
            "cos_sim_mean":   float(np.nanmean(a["cos_sim_mean"])),
            "cos_sim_std":    float(np.nanmean(a["cos_sim_std"])),
            "twonn_id":       float(np.mean(valid_id)) if valid_id else float("nan"),
        }

    inter_results = {}
    for gap in range(n_layers):
        ia = inter_acc[gap]
        inter_results[gap] = {
            "cka":            float(np.mean(ia["cka"])),
            "cosine_sim":     float(np.mean(ia["cosine_sim"])),
            "residual_ratio": float(np.mean(ia["residual_ratio"])),
        }

    model.train()
    return layer_results, inter_results

def get_lr(step, cfg):
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * step / cfg["warmup_steps"]
    progress = (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"])
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * progress))

def train(cfg):
    device = cfg["device"]
    print(f"Device: {device}")
    print("Loading data...")
    train_loader, val_loader = load_data(cfg)

    model    = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params/1e6:.2f}M")

    optimizer     = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.1)
    all_results   = {}   # step → {"layer": ..., "inter": ...}
    loss_log      = []   # list of {step, train_loss, val_loss}
    measure_steps = set(cfg["measure_every"])
    recent_train  = []

    step = 0
    model.train()
    t0   = time.time()
    pbar = tqdm(total=cfg["max_steps"], desc="Training")

    while step < cfg["max_steps"]:
        for x, y in train_loader:
            if step >= cfg["max_steps"]: break

            lr = get_lr(step, cfg)
            for pg in optimizer.param_groups: pg["lr"] = lr

            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()

            recent_train.append(loss.item())
            step += 1
            pbar.update(1)
            pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{lr:.2e}")

            if step in measure_steps:
                print(f"\n[Step {step}] Measuring...")

                # 1. losses
                avg_train = float(np.mean(recent_train[-200:]))
                val_loss  = evaluate_val_loss(model, val_loader, cfg)
                recent_train = []
                loss_log.append({"step": step, "train_loss": avg_train, "val_loss": val_loss})
                print(f"  train_loss={avg_train:.4f}  val_loss={val_loss:.4f}")

                # 2. rank + redundancy + inter-layer
                layer_results, inter_results = measure_all(model, val_loader, cfg)
                all_results[step] = {"layer": layer_results, "inter": inter_results}

                # quick console summary
                labels = ["Emb"] + [f"L{i+1}" for i in range(cfg["n_layers"])]
                eff    = [layer_results[l]["effective_rank"] for l in range(cfg["n_layers"] + 1)]
                ckas   = [inter_results[g]["cka"]            for g in range(cfg["n_layers"])]
                rrats  = [inter_results[g]["residual_ratio"] for g in range(cfg["n_layers"])]
                print("  eff_ranks     :", {l: f"{r:.1f}" for l, r in zip(labels, eff)})
                print("  CKA(l→l+1)   :", [f"{v:.3f}" for v in ckas])
                print("  Residual ratio:", [f"{v:.3f}" for v in rrats])

    pbar.close()
    elapsed = time.time() - t0
    print(f"\nTraining done in {elapsed/60:.1f} min")

    # save JSON
    def to_serial(obj):
        if isinstance(obj, np.ndarray):  return obj.tolist()
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, dict):        return {str(k): to_serial(v) for k, v in obj.items()}
        if isinstance(obj, list):        return [to_serial(i) for i in obj]
        return obj

    with open(os.path.join(cfg["save_dir"], "rank_results.json"), "w") as f:
        json.dump(to_serial(all_results), f, indent=2)
    with open(os.path.join(cfg["save_dir"], "loss_log.json"), "w") as f:
        json.dump(loss_log, f, indent=2)
    print(f"Results saved to {cfg['save_dir']}/")


    return all_results, loss_log

all_results, loss_log = train(CFG)

print("\n=== Final Profile (last checkpoint) ===")
final_step   = max(all_results.keys())
labels       = ["Emb"] + [f"L{i+1}" for i in range(CFG["n_layers"])]

print(f"\n{'Layer':>5} | {'eff_rank':>9} | {'stable_r':>9} | {'part_r':>8} | "
    f"{'cos_sim':>8} | {'twonn_id':>9} | {'var@16':>7}")
print("-" * 75)
for li, label in enumerate(labels):
  r = all_results[final_step]["layer"][li]
  print(f"{label:>5} | {r['effective_rank']:9.2f} | {r['stable_rank']:9.2f} | "
        f"{r['part_ratio']:8.2f} | {r['cos_sim_mean']:8.4f} | "
        f"{r['twonn_id']:9.2f} | {r['var_explained'][16]:7.2%}")

print(f"\n{'Gap':>8} | {'CKA':>7} | {'cos_sim':>8} | {'res_ratio':>10}")
print("-" * 45)
for g in range(CFG["n_layers"]): # type: ignore
  ir = all_results[final_step]["inter"][g]
  print(f"L{g}→L{g+1}  | {ir['cka']:7.4f} | {ir['cosine_sim']:8.4f} | {ir['residual_ratio']:10.4f}")


import json
import os
import numpy as np

# ── point this at your results folder ────────────────────────────────────────
SAVE_DIR = CFG["save_dir"]   # change if you used a different save_dir

# ── CFG subset needed by the plot functions ───────────────────────────────────
CFG = dict(
    n_layers        = 6,
    topk_components = [4, 8, 16, 32],
    save_dir        = SAVE_DIR,
)

def load_results(save_dir):
    rank_path = os.path.join(save_dir, "rank_results.json")
    loss_path = os.path.join(save_dir, "loss_log.json")

    with open(rank_path) as f:
        raw = json.load(f)

    # JSON keys are always strings; convert outer step keys back to int
    # and inner layer/gap keys back to int as well
    all_results = {}
    for step_str, step_data in raw.items():
        step = int(step_str)
        layer_data = {}
        for li_str, metrics in step_data["layer"].items():
            li = int(li_str)
            # var_explained keys are also strings in JSON
            if "var_explained" in metrics:
                metrics["var_explained"] = {
                    int(k): v for k, v in metrics["var_explained"].items()
                }
            layer_data[li] = metrics
        inter_data = {}
        for gap_str, metrics in step_data["inter"].items():
            inter_data[int(gap_str)] = metrics
        all_results[step] = {"layer": layer_data, "inter": inter_data}

    with open(loss_path) as f:
        loss_log = json.load(f)

    print(f"Loaded {len(all_results)} checkpoints from {rank_path}")
    print(f"Loaded {len(loss_log)} loss entries from {loss_path}")
    return all_results, loss_log


import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import FuncFormatter

mpl.rcParams.update({
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "font.family":       "DejaVu Sans",
    "font.size":         12,
    "axes.titlesize":    13,
    "axes.labelsize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   9,
    "legend.framealpha": 0.85,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.25,
    "grid.linestyle":    "--",
    "lines.linewidth":   2.0,
    "lines.markersize":  6,
})

_FIG_W       = 8
_FIG_H       = 5
N_PLOT_STEPS = 8   # legend entries for profile/inter-layer plots


def _subsample_steps(steps, n=N_PLOT_STEPS):
    steps = sorted(steps)
    if len(steps) <= n:
        return steps
    indices = np.round(np.linspace(0, len(steps) - 1, n)).astype(int)
    return [steps[i] for i in indices]


def _save(fig, path, close=True):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {path}")
    if close:
        plt.close(fig)


# ── loss curves ───────────────────────────────────────────────────────────────
def plot_loss_curves(loss_log, cfg):
    save_dir = cfg["save_dir"]
    steps = [t["step"]       for t in loss_log]
    tr    = [t["train_loss"] for t in loss_log]
    vl    = [t["val_loss"]   for t in loss_log]

    fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
    ax.plot(steps, tr, color="#2563EB", lw=1.8)
    ax.set_title("Train Loss")
    ax.set_xlabel("Training Step"); ax.set_ylabel("Loss")
    _save(fig, os.path.join(save_dir, "loss_train.png"))

    fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
    ax.plot(steps, vl, color="#DC2626", lw=1.8)
    ax.set_title("Validation Loss")
    ax.set_xlabel("Training Step"); ax.set_ylabel("Loss")
    _save(fig, os.path.join(save_dir, "loss_val.png"))


# ── rank profiles ─────────────────────────────────────────────────────────────
def plot_rank_profiles(all_results, cfg):
    save_dir     = cfg["save_dir"]
    all_steps    = sorted(all_results.keys())
    plot_steps   = _subsample_steps(all_steps)
    n_layers     = cfg["n_layers"]
    layer_ids    = list(range(n_layers + 1))
    layer_labels = ["Emb"] + [f"L{i+1}" for i in range(n_layers)]
    colors       = plt.cm.viridis(np.linspace(0.1, 0.95, len(plot_steps)))

    def _line_plot(key, title, ylabel, fname):
        fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
        for color, step in zip(colors, plot_steps):
            vals = [all_results[step]["layer"][l][key] for l in layer_ids]
            ax.plot(layer_labels, vals, marker="o", label=f"step {step}", color=color)
        ax.set_title(title); ax.set_xlabel("Layer"); ax.set_ylabel(ylabel)
        ax.legend(loc="best", ncol=2)
        _save(fig, os.path.join(save_dir, fname))

    _line_plot("effective_rank", "Effective Rank (Roy & Vetterli)",
               "exp(H(singular values))", "rank_profile_effective_rank.png")
    _line_plot("stable_rank",    "Stable Rank",
               "‖X‖²_F / ‖X‖²_2",        "rank_profile_stable_rank.png")
    _line_plot("part_ratio",     "Participation Ratio",
               "PR",                       "rank_profile_participation_ratio.png")
    _line_plot("cos_sim_mean",   "Token Cosine Similarity (mean)\nhigh = redundant",
               "Mean cos-sim",             "rank_profile_cosine_sim.png")
    _line_plot("twonn_id",       "TWO-NN Intrinsic Dimensionality\nlow = collapsed",
               "ID estimate",              "rank_profile_twonn.png")

    final_step = all_steps[-1]
    colors_ve  = plt.cm.tab10(np.linspace(0, 0.4, len(cfg["topk_components"])))
    fig, ax    = plt.subplots(figsize=(_FIG_W, _FIG_H))
    for c, k in zip(colors_ve, cfg["topk_components"]):
        vals = [all_results[final_step]["layer"][l]["var_explained"][k] for l in layer_ids]
        ax.plot(layer_labels, vals, marker="^", label=f"top-{k}", color=c)
    ax.set_title(f"Variance Explained by Top-k  (step {final_step})")
    ax.set_xlabel("Layer"); ax.set_ylabel("Fraction of Variance")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend(loc="best")
    _save(fig, os.path.join(save_dir, "rank_profile_var_explained.png"))


# ── inter-layer ───────────────────────────────────────────────────────────────
def plot_inter_layer(all_results, cfg):
    save_dir   = cfg["save_dir"]
    all_steps  = sorted(all_results.keys())
    plot_steps = _subsample_steps(all_steps)
    n_layers   = cfg["n_layers"]
    gap_ids    = list(range(n_layers))
    gap_labels = [f"L{i}→{i+1}" for i in range(n_layers)]
    colors     = plt.cm.plasma(np.linspace(0.1, 0.9, len(plot_steps)))

    for key, title, ylabel, fname in [
        ("cka",
         "Linear CKA (consecutive layers)",
         "CKA  [0 = different, 1 = identical]",
         "inter_layer_cka.png"),
        ("cosine_sim",
         "Mean Token Cosine Sim (Xₗ vs Xₗ₊₁)\nhigh = small change",
         "cos-sim",
         "inter_layer_cosine_sim.png"),
        ("residual_ratio",
         "Residual Contribution Ratio  ‖Δ‖ / ‖x+Δ‖\nlow = residual dominates",
         "ratio",
         "inter_layer_residual_ratio.png"),
    ]:
        fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
        for color, step in zip(colors, plot_steps):
            vals = [all_results[step]["inter"][g][key] for g in gap_ids]
            ax.plot(gap_labels, vals, marker="o", label=f"step {step}", color=color)
        ax.set_title(title); ax.set_xlabel("Layer gap"); ax.set_ylabel(ylabel)
        ax.legend(loc="best", ncol=2)
        _save(fig, os.path.join(save_dir, fname))


# ── rank dynamics ─────────────────────────────────────────────────────────────
def plot_rank_dynamics(all_results, cfg):
    save_dir     = cfg["save_dir"]
    all_steps    = sorted(all_results.keys())
    n_layers     = cfg["n_layers"]
    layer_ids    = list(range(n_layers + 1))
    layer_labels = ["Emb"] + [f"L{i+1}" for i in range(n_layers)]
    colors       = plt.cm.tab10(np.linspace(0, 1, len(layer_ids)))

    fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
    for color, li, label in zip(colors, layer_ids, layer_labels):
        eff = [all_results[s]["layer"][li]["effective_rank"] for s in all_steps]
        ax.plot(all_steps, eff, label=label, color=color, lw=1.5)
    ax.set_title("Effective Rank Dynamics During Training")
    ax.set_xlabel("Training Step"); ax.set_ylabel("Effective Rank")
    ax.legend(loc="lower right", ncol=2)
    _save(fig, os.path.join(save_dir, "rank_dynamics_effective_rank.png"))

    fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
    for color, li, label in zip(colors, layer_ids, layer_labels):
        idd = [all_results[s]["layer"][li]["twonn_id"] for s in all_steps]
        ax.plot(all_steps, idd, label=label, color=color, lw=1.5)
    ax.set_title("TWO-NN Intrinsic Dimensionality During Training")
    ax.set_xlabel("Training Step"); ax.set_ylabel("Intrinsic Dimensionality")
    ax.legend(loc="lower right", ncol=2)
    _save(fig, os.path.join(save_dir, "rank_dynamics_twonn.png"))


# ── redundancy heatmaps ───────────────────────────────────────────────────────
def plot_redundancy_heatmap(all_results, cfg):
    save_dir     = cfg["save_dir"]
    all_steps    = sorted(all_results.keys())
    n_layers     = cfg["n_layers"]
    layer_ids    = list(range(n_layers + 1))
    layer_labels = ["Emb"] + [f"L{i+1}" for i in range(n_layers)]
    gap_labels   = [f"L{i}→{i+1}" for i in range(n_layers)]

    cos_mat = np.array([[all_results[s]["layer"][l]["cos_sim_mean"]
                         for s in all_steps] for l in layer_ids])
    cka_mat = np.array([[all_results[s]["inter"][g]["cka"]
                         for s in all_steps] for g in range(n_layers)])

    n_ticks   = min(10, len(all_steps))
    tick_idx  = np.round(np.linspace(0, len(all_steps) - 1, n_ticks)).astype(int)
    tick_lbls = [str(all_steps[i]) for i in tick_idx]

    for mat, ylabels, title, cmap, fname in [
        (cos_mat, layer_labels,
         "Token Cosine Similarity  (high = redundant)",
         "YlOrRd", "heatmap_cosine_sim.png"),
        (cka_mat, gap_labels,
         "Linear CKA (consecutive layers)  — high = similar",
         "Blues",  "heatmap_cka.png"),
    ]:
        fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(tick_lbls, rotation=45, ha="right")
        ax.set_yticks(range(len(ylabels)))
        ax.set_yticklabels(ylabels)
        ax.set_xlabel("Training Step"); ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
        ax.grid(False)
        _save(fig, os.path.join(save_dir, fname))

if __name__ == "__main__":
    os.makedirs(SAVE_DIR, exist_ok=True)

    all_results, loss_log = load_results(SAVE_DIR)

    print("\nGenerating plots...")
    plot_loss_curves(loss_log, CFG)
    plot_rank_profiles(all_results, CFG)
    plot_inter_layer(all_results, CFG)
    plot_rank_dynamics(all_results, CFG)
    plot_redundancy_heatmap(all_results, CFG)

    print(f"\nDone — all plots saved to '{SAVE_DIR}/'")

