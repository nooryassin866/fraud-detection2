from analyze_fraud import load_inputs, score_transactions, summarize_results


def test_summary_reports_fraud_loss_dollars():
    accounts, transactions, chargebacks = load_inputs()
    summary = summarize_results(score_transactions(transactions, accounts), chargebacks)
    assert summary["fraud_loss_usd"].sum() == chargebacks["loss_amount_usd"].sum()


def test_known_fraud_is_not_labelled_low_risk():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    assert (fraud["risk_label"] != "low").all()
