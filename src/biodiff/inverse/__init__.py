"""Source imaging: conditioning the prior on measured scalp EEG through `L`."""

from biodiff.inverse.baselines import (
    apply_kernel,
    mne_kernel,
    sloreta_kernel,
    solve_mne,
    solve_sloreta,
)
from biodiff.inverse.dps import (
    dps_sample,
    leadfield_for_normalized_sources,
    posterior_samples,
)

__all__ = [
    "apply_kernel",
    "mne_kernel",
    "sloreta_kernel",
    "solve_mne",
    "solve_sloreta",
    "dps_sample",
    "leadfield_for_normalized_sources",
    "posterior_samples",
]
