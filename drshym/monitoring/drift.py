from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from prometheus_client import Gauge

# Prom metrics
PSI_GAUGE = Gauge("drift_psi", "Population Stability Index vs reference", ["domain", "feature"])
KL_GAUGE = Gauge("drift_kl", "KL divergence vs reference", ["domain", "feature"])


@dataclass
class RollingStat:
    window: int
    values: list[float]

    def push(self, v: float) -> None:
        self.values.append(v)
        if len(self.values) > self.window:
            self.values.pop(0)

    @property
    def mean(self) -> float:
        return float(np.mean(self.values)) if self.values else float("nan")

    @property
    def std(self) -> float:
        return float(np.std(self.values)) if self.values else float("nan")


class DriftMonitor:
    """
    Online drift monitor with:
      - Reference histogram (saved/loaded)
      - PSI and KL vs reference
      - Rolling window smoothing for alerting
    """

    def __init__(
        self,
        domain: str,
        feature_bins: dict[str, np.ndarray],
        ref_dir: str = "data/drift_refs",
        window: int = 120,
    ):
        self.domain = domain
        self.feature_bins = feature_bins  # {feature: np.array(bin_edges)}
        self.ref_dir = Path(ref_dir)
        self.ref_dir.mkdir(parents=True, exist_ok=True)
        self.ref_hist: dict[str, np.ndarray] = {}  # normalized
        self.roll: dict[str, RollingStat] = {k: RollingStat(window, []) for k in feature_bins}
        self._lock = threading.Lock()
        self._load_or_init()

    def _ref_path(self) -> Path:
        return self.ref_dir / f"{self.domain}_ref.json"

    def _load_or_init(self):
        p = self._ref_path()
        if p.exists():
            with open(p) as f:
                obj = json.load(f)
            for feat, hist in obj["ref_hist"].items():
                self.ref_hist[feat] = np.array(hist, dtype=np.float64)
        else:
            # cold start: reference = uniform (safe default). You can overwrite later via set_reference().
            for feat, bins in self.feature_bins.items():
                n = len(bins) - 1
                self.ref_hist[feat] = np.ones(n, dtype=np.float64) / n
            self._persist()

    def _persist(self):
        with open(self._ref_path(), "w") as f:
            json.dump({"ref_hist": {k: v.tolist() for k, v in self.ref_hist.items()}}, f)

    def set_reference(self, feature_samples: dict[str, np.ndarray]) -> None:
        """
        Set reference hist from a baseline slice (e.g., last week’s production traffic or curated validation set).
        """
        with self._lock:
            for feat, x in feature_samples.items():
                bins = self.feature_bins[feat]
                counts, _ = np.histogram(x, bins=bins)
                hist = counts.astype(np.float64)
                hist = hist / max(hist.sum(), 1.0)
                self.ref_hist[feat] = hist
            self._persist()

    @staticmethod
    def _psi(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
        # PSI = sum( (p - q) * ln(p/q) )
        p = np.clip(p, eps, 1.0)
        q = np.clip(q, eps, 1.0)
        return float(np.sum((p - q) * np.log(p / q)))

    @staticmethod
    def _kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
        # KL(p||q) = sum p * ln(p/q)
        p = np.clip(p, eps, 1.0)
        q = np.clip(q, eps, 1.0)
        return float(np.sum(p * np.log(p / q)))

    def observe(self, feature_values: dict[str, np.ndarray]) -> dict[str, tuple[float, float]]:
        """
        Observe a mini-batch of feature values -> compute PSI/KL vs reference.
        Returns {feature: (psi, kl)}.
        """
        out = {}
        with self._lock:
            for feat, x in feature_values.items():
                bins = self.feature_bins[feat]
                counts, _ = np.histogram(x, bins=bins)
                hist = counts.astype(np.float64)
                hist = hist / max(hist.sum(), 1.0)
                psi = self._psi(hist, self.ref_hist[feat])
                kl = self._kl(hist, self.ref_hist[feat])

                self.roll[feat].push(psi)
                PSI_GAUGE.labels(self.domain, feat).set(psi)
                KL_GAUGE.labels(self.domain, feat).set(kl)

                out[feat] = (psi, kl)
        return out
