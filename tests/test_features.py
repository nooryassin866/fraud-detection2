"""Tests for joining transactions to accounts and the derived feature columns."""

import pandas as pd

from features import build_model_frame


def _transactions(**columns):
    data = {
        "transaction_id": [1, 2, 3, 4],
        "account_id": [10, 10, 20, 30],
        "amount_usd": [999.99, 1000.0, 50.0, 5000.0],
        "failed_logins_24h": [0, 1, 2, 3],
    }
    data.update(columns)
    return pd.DataFrame(data)


def _accounts():
    return pd.DataFrame(
        {
            "account_id": [10, 20],
            "prior_chargebacks": [0, 2],
            "kyc_level": ["full", "basic"],
        }
    )


def test_every_transaction_is_kept_once():
    frame = build_model_frame(_transactions(), _accounts())
    assert len(frame) == 4
    assert frame["transaction_id"].tolist() == [1, 2, 3, 4]


def test_account_details_are_attached():
    frame = build_model_frame(_transactions(), _accounts()).set_index("transaction_id")
    assert frame.loc[3, "prior_chargebacks"] == 2
    assert frame.loc[3, "kyc_level"] == "basic"


def test_transaction_with_unknown_account_is_kept_with_blank_details():
    # Account 30 is not in the accounts table; the transaction must not be dropped.
    frame = build_model_frame(_transactions(), _accounts()).set_index("transaction_id")
    assert 4 in frame.index
    assert pd.isna(frame.loc[4, "prior_chargebacks"])


def test_is_large_amount_threshold():
    frame = build_model_frame(_transactions(), _accounts()).set_index("transaction_id")
    assert frame.loc[1, "is_large_amount"] == 0  # $999.99
    assert frame.loc[2, "is_large_amount"] == 1  # $1,000.00
    assert frame.loc[4, "is_large_amount"] == 1


def test_login_pressure_buckets():
    tx = _transactions(
        transaction_id=[1, 2, 3, 4, 5, 6],
        account_id=[10] * 6,
        amount_usd=[10.0] * 6,
        failed_logins_24h=[0, 1, 2, 3, 50, 100],
    )
    frame = build_model_frame(tx, _accounts())
    assert frame["login_pressure"].astype(str).tolist() == [
        "none", "low", "low", "high", "high", "high"
    ]


def test_inputs_are_not_modified():
    tx, accounts = _transactions(), _accounts()
    tx_before, accounts_before = tx.copy(), accounts.copy()
    build_model_frame(tx, accounts)
    pd.testing.assert_frame_equal(tx, tx_before)
    pd.testing.assert_frame_equal(accounts, accounts_before)
