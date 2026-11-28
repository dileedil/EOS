"""Ebola Optimization Search Algorithm for CI test-case selection.

Implementation of: S. R. DileepKumar and J. Mathew, "Ebola optimization search
algorithm for the enhancement of devops and cycle time reduction",
Int. J. Inf. Technol. (2023). https://doi.org/10.1007/s41870-023-01217-7
"""
__version__ = "1.0.0"

from .data import TestSuite, generate_synthetic_suites, load_history_csv, load_tfs_export  # noqa: F401
from .eosa import EOSA, EOSAConfig, binary_eosa  # noqa: F401
from .metrics import SelectionObjective, failure_rate, historical_test_matrix  # noqa: F401
