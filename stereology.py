import numpy as np

def create_log_bins(diameters: np.ndarray, n_bins: int = 12) -> np.ndarray:
    d_min = np.nanmin(diameters)
    d_max = np.nanmax(diameters)

    log_min = np.log10(d_min * 0.99)
    log_max = np.log10(d_max * 1.01)

    log_edges = np.logspace(log_min, log_max, n_bins + 1)

    return log_edges


def saltykov_unfold(counts_2d: np.ndarray) -> np.ndarray:
    counts_2d = np.asarray(counts_2d, dtype=float).copy()
    n = counts_2d.size
    counts_3d = np.zeros_like(counts_2d)

    def k(m: int) -> float:
        if m == 0: return 1.6461
        if m == 1: return 0.4561
        if m == 2: return 0.1162
        if m == 3: return 0.0415
        if m == 4: return 0.0173
        if m == 5: return 0.0079
        if m == 6: return 0.0038
        if m == 7: return 0.0018
        if m == 8: return 0.0010
        if m == 9: return 0.0003
        if m == 10: return 0.0002
        if m == 11: return 0.0002
        return 0.0

    # Rücksubstitution von der größten Klasse abwärts
    for i in range(n - 1, -1, -1):
        s = counts_2d[i]
        for m, j in enumerate(range(i + 1, n), start=1):
            s -= k(m) * counts_3d[j]
        counts_3d[i] = max(s, 0.0)

    return counts_3d


def volume_weighted_from_counts(bin_centers: np.ndarray, counts_3d: np.ndarray) -> np.ndarray:
    bin_centers = np.asarray(bin_centers, dtype=float)
    counts_3d = np.asarray(counts_3d, dtype=float)
    return counts_3d * np.power(bin_centers, 3)


def weighted_stats(bin_centers: np.ndarray, counts: np.ndarray):
    w = np.asarray(counts, dtype=float)
    x = np.asarray(bin_centers, dtype=float)
    W = w.sum()
    if W <= 0:
        return float("nan"), float("nan"), 0
    mu = (w * x).sum() / W
    var = (w * (x - mu) ** 2).sum() / W
    return float(mu), float(np.sqrt(var)), int(W)
