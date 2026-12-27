"""E-GraphSAGE (Lo et al., 2022) in plain PyTorch, without a graph library."""

import torch
from torch import nn


class NeighbourMean(torch.autograd.Function):
    """Multiply by the averaging matrix, with its transpose ready for the gradient."""

    @staticmethod
    def forward(ctx, h, matrix, transposed):
        ctx.transposed = transposed
        return matrix @ h

    @staticmethod
    def backward(ctx, gradient):
        return ctx.transposed @ gradient, None, None


class Layer(nn.Module):
    """Average the messages from every touching flow, then update the endpoint.

    A message joins the neighbour's state with the flow's features. The paper's
    equation shows only the flow's features; the authors' code uses both, and so
    does this. Messages are linear, so averaging the inputs first gives the same
    result as averaging the messages, at a fraction of the cost.
    """

    def __init__(self, node_in, edge_in, out):
        super().__init__()
        self.message = nn.Linear(node_in + edge_in, out)
        self.update = nn.Linear(node_in + out, out)

    def forward(self, h, graph):
        neighbours = NeighbourMean.apply(h, graph.neighbours, graph.transposed)
        average = self.message(torch.cat([neighbours, graph.mean_features], 1))
        return torch.relu(self.update(torch.cat([h, average], 1)))


class EGraphSAGE(nn.Module):
    """Two layers of 128 units. A flow is classified from its two endpoints."""

    def __init__(self, features, classes, hidden=128, dropout=0.2):
        super().__init__()
        self.first = Layer(features, features, hidden)
        self.second = Layer(hidden, features, hidden)
        self.dropout = nn.Dropout(dropout)
        # Together these two are one linear layer on the joined endpoints.
        self.from_source = nn.Linear(hidden, classes)
        self.from_target = nn.Linear(hidden, classes, bias=False)

    def forward(self, graph):
        h = torch.ones(graph.nodes, graph.features.shape[1])
        h = self.second(self.dropout(self.first(h, graph)), graph)
        return self.from_source(h)[graph.source] + self.from_target(h)[graph.target]


class FlowOnly(nn.Module):
    """The same size of network, but each flow is judged alone."""

    def __init__(self, features, classes, hidden=128, dropout=0.2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(features, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, classes),
        )

    def forward(self, graph):
        return self.layers(graph.features)


def train(model, graph, y, epochs, seed):
    """Adam at 0.001 with class weights, as in the authors' code."""
    torch.manual_seed(seed)
    for module in model.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    y = torch.tensor(y)
    counts = torch.bincount(y).float()
    loss = nn.CrossEntropyLoss(weight=len(y) / (len(counts) * counts))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for _ in range(epochs):
        optimiser.zero_grad()
        loss(model(graph), y).backward()
        optimiser.step()
    return model.eval()


@torch.no_grad()
def predict(model, graph):
    return model(graph).argmax(1).numpy()
