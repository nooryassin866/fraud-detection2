"""Tests for the transaction risk score and risk labels.

Each rule is tested on its own by starting from a low-risk baseline
transaction (score 0) and changing one field. Boundary values sit on
both sides of every threshold, so an off-by-one or a reversed sign in
any rule fails a test.
"""

import pytest

from risk_rules import label_risk, score_transaction


def _baseline_tx(**overrides):
    """A low-risk domestic transaction that scores 0; tests change one field at a time."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


def test_baseline_transaction_scores_zero():
    assert score_transaction(_baseline_tx()) == 0


# --- Each rule at and around its thresholds ---------------------------------

@pytest.mark.parametrize(
    "device_risk_score, expected",
    [(0, 0), (39, 0), (40, 10), (69, 10), (70, 25), (100, 25)],
)
def test_device_risk_points(device_risk_score, expected):
    assert score_transaction(_baseline_tx(device_risk_score=device_risk_score)) == expected


@pytest.mark.parametrize("is_international, expected", [(0, 0), (1, 15)])
def test_international_points(is_international, expected):
    assert score_transaction(_baseline_tx(is_international=is_international)) == expected


@pytest.mark.parametrize(
    "amount_usd, expected",
    [(0, 0), (499.99, 0), (500, 10), (999.99, 10), (1000, 25), (50000, 25)],
)
def test_amount_points(amount_usd, expected):
    assert score_transaction(_baseline_tx(amount_usd=amount_usd)) == expected


@pytest.mark.parametrize(
    "velocity_24h, expected",
    [(0, 0), (2, 0), (3, 5), (5, 5), (6, 20), (50, 20)],
)
def test_velocity_points(velocity_24h, expected):
    assert score_transaction(_baseline_tx(velocity_24h=velocity_24h)) == expected


@pytest.mark.parametrize(
    "failed_logins_24h, expected",
    [(0, 0), (1, 0), (2, 10), (4, 10), (5, 20), (30, 20)],
)
def test_failed_login_points(failed_logins_24h, expected):
    assert score_transaction(_baseline_tx(failed_logins_24h=failed_logins_24h)) == expected


@pytest.mark.parametrize(
    "prior_chargebacks, expected",
    [(0, 0), (1, 5), (2, 20), (10, 20)],
)
def test_prior_chargeback_points(prior_chargebacks, expected):
    assert score_transaction(_baseline_tx(prior_chargebacks=prior_chargebacks)) == expected


# --- Direction: every risk signal must raise the score -----------------------

RISK_SIGNALS = {
    "device_risk_score": 85,
    "is_international": 1,
    "amount_usd": 1500,
    "velocity_24h": 9,
    "failed_logins_24h": 6,
    "prior_chargebacks": 3,
}


@pytest.mark.parametrize("field", sorted(RISK_SIGNALS))
def test_each_signal_raises_an_already_nonzero_score(field):
    """Adding a risk signal on top of others must raise the score.

    Starting above zero matters: a rule that subtracts points is hidden
    by the 0 floor when tested alone, which is how the original reversed
    rules went unnoticed.
    """
    moderate = {"amount_usd": 600, "velocity_24h": 3}  # 15 points, well below the cap
    if field in moderate:
        moderate = {"device_risk_score": 45, "failed_logins_24h": 2}  # 20 points
    base = score_transaction(_baseline_tx(**moderate))
    with_signal = score_transaction(_baseline_tx(**{**moderate, field: RISK_SIGNALS[field]}))
    assert base > 0
    assert with_signal > base


def test_points_add_up_across_rules():
    tx = _baseline_tx(device_risk_score=45, amount_usd=600, velocity_24h=3)
    assert score_transaction(tx) == 10 + 10 + 5


# --- Score range ---------------------------------------------------------------

def test_score_is_capped_at_100():
    # Raw points would be 25 + 15 + 25 + 20 + 20 + 20 = 125.
    assert score_transaction(_baseline_tx(**RISK_SIGNALS)) == 100


@pytest.mark.parametrize("device", [0, 45, 90])
@pytest.mark.parametrize("international", [0, 1])
@pytest.mark.parametrize("amount", [10, 700, 3000])
@pytest.mark.parametrize("velocity", [1, 4, 8])
@pytest.mark.parametrize("logins", [0, 3, 6])
@pytest.mark.parametrize("chargebacks", [0, 1, 4])
def test_score_always_between_0_and_100(device, international, amount, velocity, logins, chargebacks):
    score = score_transaction(
        {
            "device_risk_score": device,
            "is_international": international,
            "amount_usd": amount,
            "velocity_24h": velocity,
            "failed_logins_24h": logins,
            "prior_chargebacks": chargebacks,
        }
    )
    assert 0 <= score <= 100


def test_extra_fields_are_ignored():
    tx = _baseline_tx(customer_name="Test", merchant_category="grocery")
    assert score_transaction(tx) == 0


def test_missing_field_raises_clear_error():
    tx = _baseline_tx()
    del tx["velocity_24h"]
    with pytest.raises(KeyError, match="velocity_24h"):
        score_transaction(tx)


# --- Labels --------------------------------------------------------------------

@pytest.mark.parametrize(
    "score, expected",
    [(0, "low"), (29, "low"), (30, "medium"), (59, "medium"), (60, "high"), (100, "high")],
)
def test_label_risk_boundaries(score, expected):
    assert label_risk(score) == expected


# --- Realistic scenarios -------------------------------------------------------

def test_account_takeover_pattern_is_high_risk():
    # Mirrors transaction 50011: risky device, international, burst of activity.
    tx = _baseline_tx(
        device_risk_score=85,
        is_international=1,
        amount_usd=1400,
        velocity_24h=8,
        failed_logins_24h=7,
        prior_chargebacks=1,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_small_fraud_on_risky_device_is_still_high_risk():
    # Mirrors transaction 50014: only $49.99, but every behavioural signal is bad.
    tx = _baseline_tx(
        device_risk_score=72,
        is_international=1,
        amount_usd=49.99,
        velocity_24h=9,
        failed_logins_24h=7,
        prior_chargebacks=3,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_large_legitimate_purchase_is_not_high_risk():
    # Mirrors transaction 50018: big VIP travel booking from a clean, domestic profile.
    tx = _baseline_tx(device_risk_score=55, amount_usd=2400)
    assert label_risk(score_transaction(tx)) != "high"


def test_everyday_purchase_is_low_risk():
    tx = _baseline_tx(amount_usd=45.20, device_risk_score=8)
    assert label_risk(score_transaction(tx)) == "low"
