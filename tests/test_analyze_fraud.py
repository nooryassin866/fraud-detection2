"""Tests for scoring the full dataset and the business summary.

Summary tests use small hand-built tables so the expected numbers can be
checked by eye. A final group runs on the real CSV files as a guard
against the scoring drifting away from known fraud outcomes.
"""

import pandas as pd
import pytest

from analyze_fraud import load_inputs, score_transactions, summarize_results


def _scored(rows):
    """Build a minimal scored frame: (transaction_id, amount_usd, risk_label)."""
    return pd.DataFrame(rows, columns=["transaction_id", "amount_usd", "risk_label"])


def _chargebacks(rows):
    """Build a chargebacks table: (transaction_id, loss_amount_usd)."""
    return pd.DataFrame(rows, columns=["transaction_id", "loss_amount_usd"])


def _row(summary, label):
    return summary.set_index("risk_label").loc[label]


# --- summarize_results on hand-built data -------------------------------------

@pytest.fixture
def summary():
    scored = _scored(
        [
            (1, 100.0, "high"),
            (2, 300.0, "high"),
            (3, 50.0, "medium"),
            (4, 20.0, "low"),
            (5, 80.0, "low"),
        ]
    )
    chargebacks = _chargebacks([(1, 100.0), (3, 40.0)])
    return summarize_results(scored, chargebacks)


def test_summary_has_one_row_per_label(summary):
    assert sorted(summary["risk_label"]) == ["high", "low", "medium"]


def test_summary_counts_and_amounts(summary):
    high = _row(summary, "high")
    assert high["transactions"] == 2
    assert high["total_amount_usd"] == 400.0
    assert high["avg_amount_usd"] == 200.0


def test_summary_chargebacks_and_rate(summary):
    assert _row(summary, "high")["chargebacks"] == 1
    assert _row(summary, "high")["chargeback_rate"] == 0.5
    assert _row(summary, "medium")["chargeback_rate"] == 1.0
    assert _row(summary, "low")["chargebacks"] == 0
    assert _row(summary, "low")["chargeback_rate"] == 0.0


def test_summary_fraud_loss_uses_loss_amount_not_transaction_amount(summary):
    # Transaction 3 was $50 but the recorded loss is $40 (partial recovery).
    assert _row(summary, "medium")["fraud_loss_usd"] == 40.0
    assert _row(summary, "high")["fraud_loss_usd"] == 100.0
    assert _row(summary, "low")["fraud_loss_usd"] == 0.0


def test_summary_has_no_blank_values(summary):
    assert not summary.isna().any().any()


def test_chargeback_for_unknown_transaction_is_ignored():
    scored = _scored([(1, 100.0, "low")])
    summary = summarize_results(scored, _chargebacks([(999, 500.0)]))
    assert _row(summary, "low")["chargebacks"] == 0
    assert _row(summary, "low")["fraud_loss_usd"] == 0.0


def test_no_chargebacks_at_all():
    scored = _scored([(1, 100.0, "low"), (2, 200.0, "high")])
    summary = summarize_results(scored, _chargebacks([]))
    assert summary["chargebacks"].sum() == 0
    assert summary["fraud_loss_usd"].sum() == 0
    assert (summary["chargeback_rate"] == 0).all()


def test_summarize_does_not_change_inputs():
    scored = _scored([(1, 100.0, "high")])
    chargebacks = _chargebacks([(1, 100.0)])
    scored_before, chargebacks_before = scored.copy(), chargebacks.copy()
    summarize_results(scored, chargebacks)
    pd.testing.assert_frame_equal(scored, scored_before)
    pd.testing.assert_frame_equal(chargebacks, chargebacks_before)


# --- score_transactions on hand-built data ------------------------------------

def test_score_transactions_adds_score_and_label_to_every_row():
    transactions = pd.DataFrame(
        {
            "transaction_id": [1, 2],
            "account_id": [10, 20],
            "amount_usd": [50.0, 1400.0],
            "device_risk_score": [10, 85],
            "is_international": [0, 1],
            "velocity_24h": [1, 8],
            "failed_logins_24h": [0, 7],
        }
    )
    accounts = pd.DataFrame({"account_id": [10, 20], "prior_chargebacks": [0, 1]})
    scored = score_transactions(transactions, accounts).set_index("transaction_id")
    assert scored.loc[1, "risk_score"] == 0
    assert scored.loc[1, "risk_label"] == "low"
    assert scored.loc[2, "risk_score"] == 100
    assert scored.loc[2, "risk_label"] == "high"


# --- End-to-end checks on the real data files ---------------------------------

@pytest.fixture(scope="module")
def real_results():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    return transactions, chargebacks, scored, summarize_results(scored, chargebacks)


def test_real_data_every_transaction_is_scored(real_results):
    transactions, _, scored, _ = real_results
    assert len(scored) == len(transactions)
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_label"]) <= {"low", "medium", "high"}


def test_real_data_summary_totals_reconcile(real_results):
    transactions, chargebacks, _, summary = real_results
    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert summary["chargebacks"].sum() == len(chargebacks)
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())


def test_real_data_known_fraud_is_never_labelled_low(real_results):
    _, chargebacks, scored, _ = real_results
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    assert len(fraud) == len(chargebacks)
    assert (fraud["risk_label"] != "low").all()


def test_real_data_high_risk_has_higher_chargeback_rate_than_low(real_results):
    summary = real_results[3]
    assert _row(summary, "high")["chargeback_rate"] > _row(summary, "low")["chargeback_rate"]


def test_real_data_fraud_scores_above_legitimate_on_average(real_results):
    _, chargebacks, scored, _ = real_results
    is_fraud = scored["transaction_id"].isin(chargebacks["transaction_id"])
    assert scored.loc[is_fraud, "risk_score"].mean() > scored.loc[~is_fraud, "risk_score"].mean()
