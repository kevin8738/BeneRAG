import numpy as np
import pandas as pd
import pytest

from benerag.figures.execution_cost import METHODS, execution_cost_figure
from benerag.figures.failure_map import failure_map_figure, share_label
from benerag.figures.main_results import DATASETS, main_results_figure
from benerag.figures.main_results import METHODS as FIG3_METHODS
from benerag.figures.matched_budget import matched_budget_figure


def test_share_label():
    assert share_label(0.03) == "0.03%" and share_label(12.34) == "12.3%" and share_label(0.0) == "0.0%"


def test_matched_budget_figure(tmp_path):
    diag = {k: {"correctness_AUROC": 0.7, "benefit_AUROC": 0.6} for k in ("F-C", "F-B", "BeneRAG")}
    budgets = {k: {"F1@30%": 0.3, "F1@50%": 0.35, "F1@70%": 0.4} for k in ("Q-C", "F-C", "Q-B", "F-B", "BeneRAG")}
    rr = np.linspace(0, 1, 101)
    sweep = {
        "always_llm_F1": 0.25,
        "always_rag_F1": 0.43,
        "RR_at_tau_star": 0.6,
        "F1_at_tau_star": 0.44,
        "curve": {"rr": rr.tolist(), "f1": (0.25 + 0.18 * rr).tolist()},
    }
    assert matched_budget_figure(diag, budgets, sweep, tmp_path / "f2.pdf").exists()


def test_main_results_figure(tmp_path):
    row = {"f1": 0.3, "u": 0.25, "f1_ci": [0.28, 0.32], "u_ci": [0.23, 0.27]}
    data = {"per_dataset": {ds: {m: row for m in FIG3_METHODS} for ds, _ in DATASETS}}
    assert main_results_figure(data, tmp_path / "f3.pdf").exists()


def test_execution_cost_figure(tmp_path):
    table = pd.DataFrame(
        {"method": list(METHODS), "errors": 0, "mean_latency_s": np.linspace(0.3, 2, len(METHODS)), "F1": 0.53}
    ).set_index("method")
    assert execution_cost_figure(table, tmp_path).exists()
    table.loc["qb", "errors"] = 1
    with pytest.raises(ValueError):
        execution_cost_figure(table, tmp_path)


def test_failure_map_figure(tmp_path):
    stats = {
        "missed": 6,
        "harmful": 3,
        "grid_missed_rate_pct": [[10.0, 5.0], [0.0, 20.0]],
        "grid_share_pct": [[50.0, 0.03], [10.0, 39.97]],
        "grid_missed": [[3, 1], [0, 2]],
        "grid_harmful": [[1, 0], [1, 1]],
        "conf_bins": ["<0.5", ">=0.5"],
        "agreement_levels": [1 / 3, 1.0],
    }
    assert failure_map_figure(stats, tmp_path).exists()
