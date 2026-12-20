import numpy as np


def plot_case_overlay(image, seg, pred=None, path=None, modality=1, n_slices=3, title=""):
    """image (C,X,Y,Z) z-scored, seg/pred (X,Y,Z) contiguous. Axial slices through the tumour centre."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cm = ListedColormap([(0, 0, 0, 0), (1, 0, 0, .6), (0, 1, 0, .6), (1, 1, 0, .8)])
    zs = np.where((seg > 0).any((0, 1)))[0]
    zs = np.linspace(zs.min(), zs.max(), n_slices).astype(int) if len(zs) else np.linspace(0, seg.shape[2] - 1, n_slices).astype(int)
    cols = 2 if pred is not None else 1
    fig, ax = plt.subplots(n_slices, cols, figsize=(4 * cols, 4 * n_slices), squeeze=False)
    for i, z in enumerate(zs):
        for j, lab in enumerate([seg] + ([pred] if pred is not None else [])):
            ax[i, j].imshow(image[modality, :, :, z].T, cmap="gray", origin="lower"); ax[i, j].imshow(lab[:, :, z].T, cmap=cm, vmin=0, vmax=3, origin="lower")
            ax[i, j].set_title(f"{'GT' if j == 0 else 'Pred'} z={z}"); ax[i, j].axis("off")
    fig.suptitle(title); fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110); plt.close(fig)
    return fig
