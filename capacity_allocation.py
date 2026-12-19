"""Joint overwrite selection using exact regularized marginal reconstruction cost."""

from inference import torch
from preservation import covariance, ridge


def select(activation, weights, count, method="joint", forbidden=()):
    centered = activation - activation.mean(dim=0)
    cov = covariance(centered)
    blocked = torch.zeros(cov.shape[0], dtype=torch.bool)
    blocked[list(forbidden)] = True
    if count > int((~blocked).sum()):
        raise ValueError("Insufficient existing neuron slots")
    scores = weights.double().square().sum(dim=0)
    if method != "joint":
        if method == "activation":
            scores *= cov.diagonal()
        elif method == "conditional":
            scores /= torch.linalg.inv(ridge(cov, 2e-3)).diagonal()
        elif method != "magnitude":
            raise ValueError(method)
        scores[blocked] = torch.inf
        slots = scores.argsort(stable=True)[:count]
        return slots, []
    precision = torch.linalg.inv(ridge(cov, 2e-3))
    write = weights.double().clone()
    chosen, marginal = [], []
    for _ in range(count):
        denominator = precision.diagonal().clamp_min(1e-12)
        cost = write.square().sum(dim=0) / denominator
        cost[blocked] = torch.inf
        index = int(cost.argmin())
        chosen.append(index)
        marginal.append(float(cost[index]))
        blocked[index] = True
        column = precision[:, index].clone()
        ratio = column / denominator[index]
        write -= write[:, index].clone()[:, None] * ratio[None, :]
        precision -= column[:, None] * ratio[None, :]
    return torch.tensor(chosen), marginal


def measured_joint_cost(activation, weights, slots):
    precision = torch.linalg.inv(ridge(covariance(activation - activation.mean(dim=0)), 2e-3))
    kept = precision[slots][:, slots]
    deleted = weights.double()[:, slots]
    return float((deleted * torch.linalg.solve(kept, deleted.T).T).sum())
