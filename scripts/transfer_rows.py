"""Reference helpers for the clean-placement bootstrap, without a thesis checkout."""
from functools import lru_cache
import hashlib
import numpy as np
from scripts.dictamen_breadth_verify import morph
CLASSES=('g','q','t','w','z')
TARGETS={'box':None,'e090':.90,'e095':.95,'e100':1.0}
def authorized_morph(archive):
    return morph


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

@lru_cache(maxsize=512)
def quantile_steps(n, m):
    """Breakpoints of the two uniform empirical quantile functions in units of 1/(nm)."""
    points = np.union1d(np.arange(n + 1, dtype=np.int64) * m,
                        np.arange(m + 1, dtype=np.int64) * n)
    lower = points[:-1]
    return lower // m, lower // n, np.diff(points) / (n * m)

def distances(sorted_a, sorted_b):
    a, b, weight = quantile_steps(len(sorted_a), len(sorted_b))
    return weight @ np.abs(sorted_a[a] - sorted_b[b])
