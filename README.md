# Graph neural network for IoT intrusion detection

A reimplementation of **Lo et al. (2022), [E-GraphSAGE: A Graph Neural Network based
Intrusion Detection System for IoT](https://arxiv.org/abs/2103.16329)**, written in
plain PyTorch without a graph library. It adds a check the paper does not include:
**does the graph itself help?**

Computers are drawn as points and network flows as lines between them. The model
judges each flow from what surrounds its two endpoints.

## Findings

Five classes: benign, DDoS, DoS, reconnaissance and theft. Mean of three runs.

| Model | Macro F1 | Weighted F1 | Weighted F1, new flows only |
| --- | --- | --- | --- |
| E-GraphSAGE, authors' mapping | 0.824 | 0.983 | 0.777 |
| E-GraphSAGE, graph kept | 0.700 | 0.957 | 0.763 |
| E-GraphSAGE, graph shuffled | 0.505 | 0.896 | 0.613 |
| Same-size network, no graph | 0.636 | 0.945 | 0.636 |
| Extra trees, no graph | **0.917** | **0.989** | **0.780** |

![Macro F1](results/macro_f1.png)

**1. The graph carries real information.** E-GraphSAGE beats a network of similar size
that sees each flow alone, and dealing the endpoints out at random destroys the gain.

**2. A simpler model still wins.** Extra trees, which ignores the graph, scores higher
and raises fewer false alarms (6% of benign flows against 20%). On flows unlike
anything in training, the two are level.

**3. Hiding the addresses changes the model.** To stop the model memorising attackers,
the authors' code gives every flow its own random source address. That also cuts most
of the graph on the source side. Keeping one address per real computer preserves the
graph but gives lower scores here.

**4. Most test flows are repeats.** 97.1% of test flows have the same eight features
as a training flow, which is why weighted scores are so high. The last column counts
only the others.

## Compared with the paper

The paper reports a weighted F1 of 0.81 on NF-BoT-IoT. The two numbers should not be
compared directly, because this project uses a public sample of its successor, NF-BoT-IoT-v2:

| | Paper | This project |
| --- | --- | --- |
| Flows | 600,100 | 113,291 |
| Benign flows | 13,859 | 405 |

Other differences:

- **Features:** limited to the eight that NF-BoT-IoT has, although v2 offers more.
- **Messages:** the paper's equation uses only the flow's features. The authors' code also uses the neighbour's state, and this project follows the code.
- **Training:** 300 passes. The authors' public notebook uses about 8,000.

## Limits

- Only about 120 benign flows and 2 theft flows are in each test set, so false alarm rates and macro F1 are rough.
- The data comes from one test bench with few machines.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m egraphsage.run                          # everything (about 45 minutes)
python -m egraphsage.run --epochs 20 --seeds 1    # a quick look
python -m pytest                                  # run the tests
```

| File | Purpose |
| --- | --- |
| `egraphsage/data.py` | Download, check and encode flows, build graphs |
| `egraphsage/model.py` | E-GraphSAGE and the network without a graph |
| `egraphsage/run.py` | All experiments |

All figures are in [results/metrics.json](results/metrics.json).

## Sources

- W. W. Lo, S. Layeghy, M. Sarhan, M. Gallagher and M. Portmann, "E-GraphSAGE: A Graph Neural Network based Intrusion Detection System for IoT", IEEE/IFIP NOMS, 2022.
- M. Sarhan, S. Layeghy and M. Portmann, NF-BoT-IoT-v2, University of Queensland. The sample comes from [renj-xu/NEGSC](https://github.com/renj-xu/NEGSC) and is not stored here.
