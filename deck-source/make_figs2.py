import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

HERE = Path(sys.argv[1]); DATA = Path(sys.argv[2])
R = json.loads((HERE / "colab_results.json").read_text())
D = json.loads((HERE / "run_data.json").read_text())
SH = json.loads((HERE / "shapes.json").read_text())
OUT = HERE / "figs2"; OUT.mkdir(exist_ok=True)

BG, BG2, TEXT, MUTED, GRID = "#FFFFFF", "#EEF3F7", "#0F2033", "#4B5B70", "#DCE3EA"
TEAL, BLUE, AMBER, CORAL = "#0E9488", "#2563EB", "#D97706", "#C2410C"
NAMES = {"modality": ["CT", "MRI"], "ct_tumor": ["Healthy", "Tumor"],
         "mri_tumor": ["Healthy", "Tumor"], "mri_subtype": ["glioma", "meningioma", "pituitary"]}
TITLE = {"modality": "Modality", "ct_tumor": "CT tumor", "mri_tumor": "MRI tumor", "mri_subtype": "MRI subtype"}
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans",
    "font.size": 14, "axes.titlesize": 16, "axes.titlecolor": TEXT, "legend.frameon": False})
CMAP = LinearSegmentedColormap.from_list("med", ["#F3F7FA", "#7CC8D4", "#0E7490"])


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def load(rel, size=None, gray=True):
    im = Image.open(DATA / rel)
    im = im.convert("L") if gray else im.convert("RGB")
    if size:
        im = im.resize((size, size))
    return np.asarray(im)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# 1. dataset samples
fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.6))
for ax, (rel, lab) in zip(axes.flat, D["samples"]):
    ax.imshow(load(rel, 256), cmap="gray"); ax.axis("off")
    ax.set_title(lab, fontsize=17, color=TEXT, pad=10)
save(fig, "samples.png")

# cover mosaic 2x2
fig, axes = plt.subplots(2, 2, figsize=(7, 7))
for ax, idx in zip(axes.flat, [3, 1, 4, 5]):
    ax.imshow(load(D["samples"][idx][0], 256), cmap="gray"); ax.axis("off")
fig.subplots_adjust(wspace=0.04, hspace=0.04)
save(fig, "cover_scans.png")

# 2. class balance
labels = ["CT · Healthy", "CT · Tumor", "MRI · Healthy", "MRI · glioma", "MRI · meningioma", "MRI · pituitary", "MRI · no subtype"]
vals = [2300, 2318, 2000, 672, 1112, 629, 587]
cols = [BLUE, BLUE, TEAL, TEAL, TEAL, TEAL, MUTED]
fig, ax = plt.subplots(figsize=(9, 5.6))
y = np.arange(len(vals))[::-1]
ax.barh(y, vals, color=cols, height=0.62)
for yi, v in zip(y, vals):
    ax.text(v + 30, yi, f"{v:,}", va="center", fontsize=15, color=TEXT)
ax.set_yticks(y, labels, fontsize=15); ax.tick_params(axis="y", colors=TEXT, length=0)
ax.set_xlim(0, 2700); ax.set_xlabel("images")
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
save(fig, "class_counts.png")

# 3. preprocessing
rel = D["samples"][3][0]
orig = load(rel, gray=False)
g = load(rel, 128)
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1, 1]})
axes[0].imshow(orig); axes[0].set_title(f"Original  {orig.shape[1]}×{orig.shape[0]}×3", pad=10)
axes[1].imshow(g, cmap="gray"); axes[1].set_title("Grayscale  128×128×1", pad=10)
r0, c0 = 52, 40
axes[1].add_patch(Rectangle((c0 - .5, r0 - .5), 8, 8, fill=False, ec=AMBER, lw=2.5))
patch = g[r0:r0 + 8, c0:c0 + 8] / 255.0
axes[2].imshow(patch, cmap="gray", vmin=0, vmax=1)
for i in range(8):
    for j in range(8):
        axes[2].text(j, i, f"{patch[i, j]:.2f}", ha="center", va="center", fontsize=10,
                     color="#0F2033" if patch[i, j] > 0.5 else "#FFFFFF")
axes[2].set_title("÷ 255  →  values 0–1", pad=10)
for ax in axes: ax.axis("off")
save(fig, "preprocess.png")

# 4. convolution demo (hand-set edge filter, for intuition)
k = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
img = g.astype(float) / 255.0
pad = np.pad(img, 1)
fm = np.zeros_like(img)
for i in range(img.shape[0]):
    for j in range(img.shape[1]):
        fm[i, j] = (pad[i:i + 3, j:j + 3] * k).sum()
relu = np.maximum(fm, 0)
pool = relu.reshape(64, 2, 64, 2).max(axis=(1, 3))
fig, axes = plt.subplots(1, 4, figsize=(18, 4.9))
axes[0].imshow(img, cmap="gray"); axes[0].set_title("Input 128×128", pad=10)
axes[1].imshow(k, cmap=LinearSegmentedColormap.from_list("k", ["#BFDBFE", "#F8FAFC", "#FDE68A"]), vmin=-2, vmax=2)
for i in range(3):
    for j in range(3):
        axes[1].text(j, i, f"{int(k[i, j]):+d}" if k[i, j] else "0", ha="center", va="center", fontsize=22, color=TEXT)
axes[1].set_title("3×3 filter (vertical edges)", pad=10)
axes[2].imshow(relu, cmap="gray"); axes[2].set_title("Conv + ReLU → 128×128", pad=10)
axes[3].imshow(pool, cmap="gray"); axes[3].set_title("MaxPool 2×2 → 64×64", pad=10)
for ax in axes: ax.axis("off")
save(fig, "conv_demo.png")


# 5. architecture diagrams
def arch(name, fname, title_heads=None):
    layers = SH[name]["layers"]
    blocks = []
    for typ, shp, _ in layers:
        if typ == "Conv2D": blocks.append(("Conv", shp, TEAL))
        elif typ == "MaxPooling2D": blocks.append(("Pool", shp, BLUE))
        elif typ == "GlobalAveragePooling2D": blocks.append(("GAP", shp, MUTED))
        elif typ == "Dense": blocks.append(("Dense", shp, AMBER))
    heads = []
    if name == "shared":
        heads = [b for b in blocks if b[0] == "Dense" and b[1][0] <= 3]
        blocks = [b for b in blocks if b not in heads] if False else blocks[:len(blocks) - len(heads)]
    fig, ax = plt.subplots(figsize=(18, 4.6))
    x = 0.0
    blocks = [("Input", [128, 128, 1], "#94A3B8")] + blocks
    for lab, shp, col in blocks:
        if len(shp) == 3:
            h = 0.6 + 2.6 * (shp[0] / 128)
            w = 0.18 + 0.55 * np.log2(max(shp[2], 1) + 1) / 7
            txt = f"{shp[0]}×{shp[1]}×{shp[2]}"
        else:
            h = 0.5 + 2.2 * min(shp[0], 128) / 128
            w = 0.22
            txt = f"{shp[0]}"
        ax.add_patch(FancyBboxPatch((x, -h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=col, ec="none", alpha=0.92))
        ax.text(x + w / 2, h / 2 + 0.22, lab, ha="center", va="bottom", fontsize=14, color=TEXT, fontweight="bold")
        ax.text(x + w / 2, -h / 2 - 0.22, txt, ha="center", va="top", fontsize=12.5, color=MUTED)
        x += max(w + 0.55, 1.25)
    if heads:
        names = ["modality · 2", "ct_tumor · 2", "mri_tumor · 2", "mri_subtype · 3"]
        x0 = x - max(0.22 + 0.55, 1.25) + 0.22
        ys = [1.5, 0.5, -0.5, -1.5]
        for y, nm in zip(ys, names):
            ax.plot([x0, x + 0.2], [0, y], color="#CBD5E1", lw=1.6, zorder=0)
            ax.add_patch(FancyBboxPatch((x + 0.2, y - 0.22), 0.22, 0.44, boxstyle="round,pad=0,rounding_size=0.05", fc=AMBER, ec="none"))
            ax.text(x + 0.6, y, nm, ha="left", va="center", fontsize=14, color=TEXT, fontweight="bold")
        x += 3.2
    ax.set_xlim(-0.3, x); ax.set_ylim(-2.4, 2.4); ax.axis("off")
    save(fig, fname)


arch("modality", "arch_modality.png")
arch("ct_tumor", "arch_ct_tumor.png")
arch("mri_tumor", "arch_mri_tumor.png")
arch("mri_subtype", "arch_mri_subtype.png")
arch("shared", "arch_shared.png")


# 6. training curves
def curves(task, fname):
    h = np.array(D["hist"][task], float)
    ep = np.arange(1, len(h) + 1)
    best = int(np.argmin(h[:, 1])) + 1
    two = h.shape[1] == 4
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(13 if two else 7.5, 4.6))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    ax.plot(ep, h[:, 0], color=BLUE, lw=2.6, label="train")
    ax.plot(ep, h[:, 1], color=AMBER, lw=2.6, label="validation")
    ax.axvline(best, color=TEAL, ls="--", lw=1.6)
    ax.scatter([best], [h[best - 1, 1]], color=TEAL, s=70, zorder=5)
    pass
    ax.set_title(f"Loss  ·  best epoch {best} of {len(h)}"); ax.set_xlabel("epoch"); ax.legend(loc="upper right"); clean(ax)
    if two:
        ax = axes[1]
        ax.plot(ep, h[:, 2], color=BLUE, lw=2.6, label="train")
        ax.plot(ep, h[:, 3], color=AMBER, lw=2.6, label="validation")
        ax.axvline(best, color=TEAL, ls="--", lw=1.6)
        ax.set_title("Accuracy"); ax.set_xlabel("epoch"); ax.legend(loc="lower right"); clean(ax)
    fig.tight_layout()
    save(fig, fname)
    return best, len(h)


epochs = {}
for t in ["modality", "ct_tumor", "mri_tumor", "mri_subtype", "shared"]:
    epochs[t] = curves(t, f"curves_{t}.png")


# 7. confusion matrices
def draw_cm(ax, cm, names, title=None, fs=18):
    from sklearn.metrics import ConfusionMatrixDisplay
    disp = ConfusionMatrixDisplay(np.array(cm), display_labels=names)
    disp.plot(ax=ax, cmap=CMAP, colorbar=False, values_format="d")
    for t in disp.text_.ravel():
        t.set_fontsize(fs); t.set_fontweight("bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    if title: ax.set_title(title, pad=10)


for t in NAMES:
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    draw_cm(ax, R["cm_sep"][t], NAMES[t], fs=22)
    fig.tight_layout(); save(fig, f"cm_{t}.png")

fig, axes = plt.subplots(2, 4, figsize=(20, 9.4))
for j, t in enumerate(NAMES):
    draw_cm(axes[0, j], R["cm_sep"][t], NAMES[t], f"{TITLE[t]} · separate", fs=16)
    draw_cm(axes[1, j], R["cm_shared"][t], NAMES[t], f"{TITLE[t]} · shared", fs=16)
    for ax in axes[:, j]:
        ax.tick_params(axis="x", labelsize=12); ax.tick_params(axis="y", labelsize=12)
fig.tight_layout(); save(fig, "cm_compare.png")

# 8. F1 bars
tasks = list(NAMES)
sep = [R["independent"][t]["macro_f1"] for t in tasks]
shr = [R["shared_multitask"][t]["macro_f1"] for t in tasks]
x = np.arange(len(tasks))
fig, ax = plt.subplots(figsize=(9.5, 5.6))
ax.bar(x - 0.2, sep, 0.4, label="4 separate CNNs", color=BLUE)
ax.bar(x + 0.2, shr, 0.4, label="1 shared CNN", color=AMBER)
for i in x:
    ax.text(i - 0.2, sep[i] + 0.012, f"{sep[i]:.2f}", ha="center", fontsize=15, color=TEXT)
    ax.text(i + 0.2, shr[i] + 0.012, f"{shr[i]:.2f}", ha="center", fontsize=15, color=TEXT)
ax.set_xticks(x, [TITLE[t] for t in tasks], color=TEXT, fontsize=15)
ax.set_ylim(0.7, 1.05); ax.set_ylabel("Macro-F1 (test)")
ax.legend(loc="upper right", ncol=2, fontsize=14); clean(ax)
save(fig, "bar_f1.png")

# 9. cascade grid
fig = plt.figure(figsize=(18, 9.2))
for n, (rel, truth, guess) in enumerate(R["picks"]):
    ok = truth == guess
    ax = fig.add_subplot(2, 4, n + 1)
    ax.imshow(load(rel, 256), cmap="gray")
    ax.set_title(f"True: {truth}\nPred: {guess}  {'✓ correct' if ok else '✗ wrong'}", fontsize=14,
                 color=TEAL if ok else CORAL, fontweight="normal" if ok else "bold", pad=8)
    ax.axis("off")
fig.tight_layout(); save(fig, "cascade_grid.png")

# 10. size vs score
fig, ax = plt.subplots(figsize=(8, 5.2))
names = ["modality", "ct_tumor", "mri_tumor", "mri_subtype"]
for t in names:
    ax.scatter(SH[t]["params"] / 1000, R["independent"][t]["macro_f1"], s=160, color=BLUE)
    ax.text(SH[t]["params"] / 1000 + 2.5, R["independent"][t]["macro_f1"], TITLE[t], va="center", fontsize=13, color=TEXT)
print(json.dumps({"epochs": epochs, "params": {k: v["params"] for k, v in SH.items()}}))
plt.close(fig)
print(sorted(p.name for p in OUT.iterdir()))
