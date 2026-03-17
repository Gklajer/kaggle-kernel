from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kernel_methods.data import load_features, load_labels
from kernel_methods.kernels import (
    CKNFeatureExtractor,
    extract_color_hog_features,
    extract_covariance_features,
    extract_scattering_features,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "report" / "images"


def to_display_rgb(flat_img: np.ndarray, q_low: float, q_high: float) -> np.ndarray:
    img = flat_img.reshape(3, 32, 32).transpose(1, 2, 0)
    if q_high <= q_low:
        return np.clip(img, 0.0, 1.0)
    img = (img - q_low) / (q_high - q_low)
    return np.clip(img, 0.0, 1.0)


def generate_samples_figure(X: np.ndarray, y: np.ndarray) -> None:
    class_names = [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ]

    q_low = float(np.percentile(X, 1.0))
    q_high = float(np.percentile(X, 99.0))

    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    for class_id, ax in enumerate(axes.flatten()):
        class_idx = np.where(y == class_id)[0]
        idx = class_idx[len(class_idx) // 2]
        ax.imshow(to_display_rgb(X[idx], q_low, q_high), interpolation="nearest")
        ax.set_title(class_names[class_id])
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(str(OUT_DIR / "samples.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def hog_energy_map(flat_img: np.ndarray, cell_size: int = 4, n_bins: int = 9) -> np.ndarray:
    gray = flat_img.reshape(3, 32, 32).mean(axis=0)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]

    magnitudes = np.sqrt(gx**2 + gy**2)
    orientations = (np.arctan2(gy, gx) % np.pi) / np.pi * n_bins
    bin_idx = orientations.astype(int).clip(0, n_bins - 1)

    n_cells_h = gray.shape[0] // cell_size
    n_cells_w = gray.shape[1] // cell_size
    cell_hists = np.zeros((n_cells_h, n_cells_w, n_bins))

    for r in range(n_cells_h):
        for c in range(n_cells_w):
            r0, r1 = r * cell_size, (r + 1) * cell_size
            c0, c1 = c * cell_size, (c + 1) * cell_size
            patch_mag = magnitudes[r0:r1, c0:c1]
            patch_bin = bin_idx[r0:r1, c0:c1]
            for b in range(n_bins):
                cell_hists[r, c, b] = patch_mag[patch_bin == b].sum()

    return cell_hists.sum(axis=2)


def vec_to_cov8(cov_vec: np.ndarray) -> np.ndarray:
    tri = cov_vec[:36]
    mat = np.zeros((8, 8), dtype=np.float64)
    idx = np.triu_indices(8)
    mat[idx] = tri
    mat[(idx[1], idx[0])] = tri
    return mat


def generate_features_figure(X: np.ndarray, y: np.ndarray) -> None:
    idx = int(np.where(y == 0)[0][0])
    x0 = X[idx : idx + 1]

    q_low = float(np.percentile(X, 1.0))
    q_high = float(np.percentile(X, 99.0))
    rgb = to_display_rgb(x0[0], q_low, q_high)

    hog_map = hog_energy_map(x0[0], cell_size=4, n_bins=9)
    scat = extract_scattering_features(x0, J=2, L=8, order=1)
    cov = extract_covariance_features(x0, cell_size=8)

    ckn = CKNFeatureExtractor(
        n_layers=2,
        n_components_1=64,
        n_components_2=128,
        n_patches_fit=8000,
        batch_size=2000,
        seed=42,
    )
    fit_subset = X[: min(1000, X.shape[0])]
    ckn.fit(fit_subset)
    ckn_vec = ckn.transform(x0)

    hog_vec = extract_color_hog_features(x0)
    h_norm = float(np.linalg.norm(hog_vec))
    s_norm = float(np.linalg.norm(scat))
    v_norm = float(np.linalg.norm(cov))
    c_norm = float(np.linalg.norm(ckn_vec))

    cov_m = vec_to_cov8(cov[0])

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    axes[0, 0].imshow(rgb, interpolation="nearest")
    axes[0, 0].set_title("Input (Preprocessed RGB)")
    axes[0, 0].axis("off")

    im1 = axes[0, 1].imshow(hog_map, cmap="magma", interpolation="nearest")
    axes[0, 1].set_title("HOG Cell Energy Map")
    axes[0, 1].set_xticks([])
    axes[0, 1].set_yticks([])
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    axes[0, 2].plot(np.abs(scat[0][: min(180, scat.shape[1])]), lw=1.2)
    axes[0, 2].set_title("Scattering Coefficients (first 180)")
    axes[0, 2].set_xlabel("Index")
    axes[0, 2].set_ylabel("Magnitude")

    im2 = axes[1, 0].imshow(cov_m, cmap="viridis", interpolation="nearest")
    axes[1, 0].set_title("Covariance (first 8x8 cell matrix)")
    axes[1, 0].set_xticks(range(8))
    axes[1, 0].set_yticks(range(8))
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)

    topk = min(64, ckn_vec.shape[1])
    top_vals = np.sort(np.abs(ckn_vec[0]))[::-1][:topk]
    axes[1, 1].bar(np.arange(topk), top_vals, width=0.9)
    axes[1, 1].set_title("CKN Activation Spectrum (top 64)")
    axes[1, 1].set_xlabel("Sorted component")
    axes[1, 1].set_ylabel("|activation|")

    axes[1, 2].bar(["HOG", "Scat", "Cov", "CKN"], [h_norm, s_norm, v_norm, c_norm])
    axes[1, 2].set_title("Feature Family Norms (single sample)")
    axes[1, 2].set_ylabel("L2 norm")

    fig.suptitle("Feature Visualization Across Methods", fontsize=14)
    fig.tight_layout()
    fig.savefig(str(OUT_DIR / "features_overview.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    X = load_features(str(ROOT / "data" / "Xtr.csv"))
    y = load_labels(str(ROOT / "data" / "Ytr.csv"))

    generate_samples_figure(X, y)
    generate_features_figure(X, y)


if __name__ == "__main__":
    main()
