"""Discrete PS-A, PS-B and memoryless controls under a four-quarter gain schedule."""
import torch
from src.samplers.names import normalize_family


def quarter_step(explorer, feasible, proposal, project, family, gain, next_index):
    """Update the two states with one common base proposal, returning feedback and output."""
    family = normalize_family(family)
    if family == 'PSA':
        return proposal + gain*(feasible-explorer), project(proposal, next_index)
    if family == 'PSB':
        updated = proposal + gain*(feasible-explorer)
        return updated, project(updated, next_index)
    projected = project(proposal, next_index)
    if family == 'PD':
        return projected, projected
    if family == 'RELAX':
        return proposal + gain*(projected-proposal), projected
    raise ValueError(f'Unknown feedback family {family}')


@torch.no_grad()
def sample_quarters(network, diffusion, initial, noise, mask, labels, project, family, gains):
    """Return every output in standardized coordinates and the number of projection calls."""
    family = normalize_family(family)
    if diffusion.steps != 100 or len(gains) != 4 or any(not 0 <= x <= 1 for x in gains):
        raise ValueError('Quarter experiment requires 100 transitions and four gains in [0,1]')
    if family not in ('PSA', 'PSB', 'PD', 'RELAX', 'Final', 'U', 'U_domain'):
        raise ValueError(f'Unknown sampler {family}')
    explorer = torch.where(mask[..., None], initial.double(), 0.)
    feasible = project(explorer, 99) if family in ('PSA', 'PSB') else None
    calls = int(feasible is not None)
    for k in range(diffusion.steps):
        j = 99-k
        x = explorer.float()
        t = torch.full((len(x),), (j+1)/100, device=x.device)
        v = network(x, t, mask, labels)
        proposal = diffusion.reverse_v(x, v, j, noise[k], mask).double()
        if family in ('PSA','PSB','RELAX','PD'):
            explorer, feasible = quarter_step(explorer, feasible, proposal, project,
                                               family, gains[k//25], max(0,j-1))
            calls += 1
        else:
            explorer = proposal
    if family == 'U':
        return explorer, calls
    if family == 'U_domain':
        clipped = torch.minimum(torch.maximum(explorer, project.lo), project.hi)
        return torch.where(mask[...,None], clipped, 0.), 1
    if family == 'Final':
        return project(explorer, 0), 1
    return feasible, calls
