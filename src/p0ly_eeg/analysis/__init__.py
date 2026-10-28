"""Analysis modules for p0ly_eeg (US-010+): ERP, PSD, TFR, connectivity, ...

Each analysis domain lives in its own submodule. All functions are pure
(stateless, no filesystem paths) and documented with array shapes per
[[SCHEMA]] §1.
"""

from p0ly_eeg.analysis.bycycle import (
    ASSIGNMENT_STATUSES,
    assign_cycle_conditions,
    bycycle_raw,
    cycle_assignment_counts,
    group_cycle_summaries,
    summarize_cycles,
)
from p0ly_eeg.analysis.cfc import (
    CFCContrastResult,
    CFCMap,
    GroupCFCResult,
    SubjectCFCResult,
    cfc_condition_contrast,
    estimate_cfc,
    group_cfc,
)
from p0ly_eeg.analysis.connectivity import (
    ConnectivityMatrices,
    GraphMetrics,
    band_average,
    difference_connectivity,
    graph_metrics,
    group_connectivity,
    spectral_connectivity,
)
from p0ly_eeg.analysis.decoding import (
    DecodingResult,
    GroupDecodingResult,
    decode_epochs,
    group_decoding,
)
from p0ly_eeg.analysis.erp import (
    ClusterPermStats,
    GroupERPResult,
    average_epochs,
    cluster_permutation_1samp,
    eeg_adjacency,
    evoked_difference,
    grand_average,
    group_erp,
)
from p0ly_eeg.analysis.psd import (
    AperiodicFit,
    average_spectrum,
    band_powers,
    fit_aperiodic,
    fit_aperiodic_channels,
    group_psd,
    psd_by_condition,
    psd_epochs,
    psd_raw,
)
from p0ly_eeg.analysis.regression import (
    GroupRegressionResult,
    RegressionResult,
    group_regression,
    regression_epochs,
)
from p0ly_eeg.analysis.tfr import (
    average_power,
    freq_grid,
    group_tfr,
    itpc,
    itpc_z,
    tfr_cluster_permutation,
    tfr_difference,
    tfr_epochs,
    tfr_power_epochs,
)
from p0ly_eeg.analysis.variability import (
    GroupVariabilityResult,
    VariabilityResult,
    group_variability,
    variability_epochs,
)

__all__ = [
    "ASSIGNMENT_STATUSES",
    "AperiodicFit",
    "CFCMap",
    "CFCContrastResult",
    "ClusterPermStats",
    "ConnectivityMatrices",
    "DecodingResult",
    "GraphMetrics",
    "GroupCFCResult",
    "GroupDecodingResult",
    "GroupERPResult",
    "GroupRegressionResult",
    "RegressionResult",
    "SubjectCFCResult",
    "GroupVariabilityResult",
    "VariabilityResult",
    "assign_cycle_conditions",
    "average_epochs",
    "average_power",
    "average_spectrum",
    "band_average",
    "band_powers",
    "cfc_condition_contrast",
    "estimate_cfc",
    "bycycle_raw",
    "freq_grid",
    "decode_epochs",
    "difference_connectivity",
    "cluster_permutation_1samp",
    "cycle_assignment_counts",
    "eeg_adjacency",
    "evoked_difference",
    "fit_aperiodic",
    "fit_aperiodic_channels",
    "grand_average",
    "group_decoding",
    "group_cycle_summaries",
    "group_erp",
    "group_connectivity",
    "group_cfc",
    "group_psd",
    "group_regression",
    "group_tfr",
    "group_variability",
    "graph_metrics",
    "itpc",
    "itpc_z",
    "psd_by_condition",
    "psd_epochs",
    "psd_raw",
    "regression_epochs",
    "spectral_connectivity",
    "summarize_cycles",
    "tfr_cluster_permutation",
    "tfr_difference",
    "tfr_epochs",
    "tfr_power_epochs",
    "variability_epochs",
]
