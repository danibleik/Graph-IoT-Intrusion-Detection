"""Load a public sample of NF-BoT-IoT-v2 and turn network flows into graphs."""

import hashlib
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore", message="Sparse")  # notices about beta status

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "NF-BoT-IoT-v2-sample.csv"
URL = ("https://raw.githubusercontent.com/renj-xu/NEGSC/"
       "11791e71fdcf6c1c9176338f1b0332c318ceea27/test/NF-BoT-IoT-v2.csv")
SHA256 = "8c36b77977f97b1e233d2f080cdd405e072f6f714a6b6d8958647be8b58b6e50"

CLASSES = ["Benign", "DDoS", "DoS", "Reconnaissance", "Theft"]
CATEGORICAL = ["PROTOCOL", "L7_PROTO", "TCP_FLAGS"]
# The eight flow features of the original NF-BoT-IoT, which the paper used.
FEATURES = [*CATEGORICAL, "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "FLOW_DURATION_MILLISECONDS"]


def load():
    """Return the flows, downloading and checking the file the first time."""
    if not PATH.exists():
        with urllib.request.urlopen(URL, timeout=120) as reply:
            content = reply.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("checksum mismatch, the file has changed")
        PATH.parent.mkdir(exist_ok=True)
        PATH.write_bytes(content)
    flows = pd.read_csv(PATH)
    flows["y"] = flows["Attack"].map(CLASSES.index)
    return flows


class Encoder:
    """Target encoding for symbols, then standardisation, fitted on training flows.

    With several classes, each symbol becomes the share of every class among
    training flows that carry it, smoothed towards the overall share.
    """

    def fit(self, flows, y):
        self.classes_ = np.unique(y)
        targets = pd.DataFrame({k: (y == k).astype(float) for k in self.classes_}, index=flows.index)
        self.prior_ = targets.mean()
        self.tables_ = {}
        for column in CATEGORICAL:
            groups = targets.groupby(flows[column])
            self.tables_[column] = (groups.sum() + 10 * self.prior_).div(groups.size() + 10, axis=0)
        raw = self._raw(flows)
        self.mean_, self.std_ = raw.mean(0), raw.std(0) + 1e-9
        return self

    def _raw(self, flows):
        parts = [flows[FEATURES[len(CATEGORICAL):]].to_numpy(float)]
        for column, table in self.tables_.items():
            encoded = table.reindex(flows[column])
            parts.append(encoded.fillna(self.prior_).to_numpy())
        return np.hstack(parts)

    def transform(self, flows):
        return ((self._raw(flows) - self.mean_) / self.std_).astype("float32")


@dataclass
class Graph:
    source: torch.Tensor  # node number of each flow's sender
    target: torch.Tensor  # node number of each flow's receiver
    features: torch.Tensor  # one row per flow
    nodes: int

    def __post_init__(self):
        """Prepare averages over the flows touching each node, in both directions."""
        sender = torch.cat([self.source, self.target])
        receiver = torch.cat([self.target, self.source])
        count = torch.bincount(receiver, minlength=self.nodes).clamp(min=1).float()
        share, shape = 1 / count[receiver], (self.nodes, self.nodes)
        self.neighbours, self.transposed = (
            torch.sparse_coo_tensor(torch.stack(pair), share, shape).coalesce().to_sparse_csr()
            for pair in ((receiver, sender), (sender, receiver))
        )
        total = torch.zeros(self.nodes, self.features.shape[1])
        total.index_add_(0, receiver, self.features.repeat(2, 1))
        self.mean_features = total / count.unsqueeze(1)


def build_graph(flows, features, mapping="per_flow", seed=0):
    """Endpoints (address and port) are nodes, flows are edges.

    mapping says how source addresses are disguised:
      per_flow     a new random address for every flow, as in the authors' code
      per_address  one random address for each real address, which keeps the graph
      shuffled     real endpoints dealt out at random, which destroys the graph
    """
    rng = np.random.default_rng(seed)
    source = flows["IPV4_SRC_ADDR"] + ":" + flows["L4_SRC_PORT"].astype(str)
    target = flows["IPV4_DST_ADDR"] + ":" + flows["L4_DST_PORT"].astype(str)
    source, target = source.to_numpy(object), target.to_numpy(object)
    if mapping == "per_flow":
        source = np.array([f"random-{i}" for i in range(len(flows))], dtype=object)
    elif mapping == "shuffled":
        source, target = rng.permutation(source), rng.permutation(target)
    elif mapping != "per_address":
        raise ValueError(f"unknown mapping: {mapping}")
    # Only node identity matters, so "per_address" needs no actual renaming.
    codes, names = pd.factorize(np.concatenate([source, target]))
    n = len(flows)
    return Graph(torch.tensor(codes[:n]), torch.tensor(codes[n:]), torch.tensor(features), len(names))
