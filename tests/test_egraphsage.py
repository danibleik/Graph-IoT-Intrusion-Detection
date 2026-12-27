import numpy as np
import pytest
import torch

from egraphsage.data import CLASSES, Encoder, Graph, build_graph, load
from egraphsage.model import EGraphSAGE, Layer, NeighbourMean, predict, train


@pytest.fixture(scope="module")
def flows():
    return load().sample(3000, random_state=0)


def test_dataset(flows):
    everything = load()
    assert len(everything) == 113_291
    assert set(everything["Attack"]) == set(CLASSES)


def test_layer_averages_messages_by_hand():
    layer = Layer(1, 1, 1)
    with torch.no_grad():
        layer.message.weight[:] = torch.tensor([[0.0, 1.0]])  # pass the flow feature on
        layer.message.bias[:] = 0
        layer.update.weight[:] = torch.tensor([[0.0, 1.0]])  # keep the average
        layer.update.bias[:] = 0
    # Node 2 touches flows with features 2 and 4; nodes 0 and 1 touch one each.
    graph = Graph(torch.tensor([0, 1]), torch.tensor([2, 2]), torch.tensor([[2.0], [4.0]]), 3)
    assert layer(torch.ones(3, 1), graph).flatten().tolist() == [2, 4, 3]


def test_averaging_first_equals_averaging_messages():
    torch.manual_seed(0)
    source, target = torch.randint(0, 9, (2, 40))
    graph, h, layer = Graph(source, target, torch.rand(40, 3), 9), torch.rand(9, 5), Layer(5, 3, 4)
    slow = []
    for node in range(9):
        messages = [layer.message(torch.cat([h[a], e])) for s, t, e in zip(source, target, graph.features)
                    for a, b in ((s, t), (t, s)) if b == node]
        average = torch.stack(messages).mean(0)
        slow.append(torch.relu(layer.update(torch.cat([h[node], average]))))
    assert torch.allclose(layer(h, graph), torch.stack(slow), atol=1e-5)


def test_gradient_of_the_neighbour_mean():
    source, target = torch.randint(0, 9, (2, 40))
    graph, h = Graph(source, target, torch.rand(40, 3), 9), torch.rand(9, 5, requires_grad=True)
    weight = torch.rand(9, 5)
    (NeighbourMean.apply(h, graph.neighbours, graph.transposed) * weight).sum().backward()
    assert torch.allclose(h.grad, graph.neighbours.to_dense().T @ weight, atol=1e-6)


def test_mappings(flows):
    x = np.zeros((len(flows), 2), dtype="float32")
    own = build_graph(flows, x, "per_flow")
    kept = build_graph(flows, x, "per_address")
    assert len(own.source.unique()) == len(flows)
    assert kept.nodes < own.nodes
    with pytest.raises(ValueError):
        build_graph(flows, x, "typo")


def test_flow_order_does_not_change_predictions(flows):
    y = np.unique(flows["y"], return_inverse=True)[1]  # the rarest class may be missing here
    X = Encoder().fit(flows, y).transform(flows)
    g = build_graph(flows, X, "per_address")
    model = train(EGraphSAGE(X.shape[1], y.max() + 1), g, y, 3, 0)
    order = torch.randperm(len(flows))
    mixed = Graph(g.source[order], g.target[order], g.features[order], g.nodes)
    assert (predict(model, mixed) == predict(model, g)[order.numpy()]).mean() > 0.999
