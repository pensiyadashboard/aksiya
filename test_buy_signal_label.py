"""Hisobotda "ijobiy tahlil" va "xarid signali" ajratilganini tekshiradi.

Xarid signali faqat KUCHLI KIRISH + hajm > 0 bo'lganda ko'rsatiladi. Yuqori ball,
bekor qilingan signal (hajm 0) yoki KUZATUV/KUTISH savdo rejasi kabi ko'rinmasligi kerak.
"""
import scanner


def _cand(**kw):
    base = dict(ticker="AAA", sector="Tech", close=100.0, tech_score=80, fund_score=70, total_score=85,
                signal="KUCHLI KIRISH", rs_vs_spy_pct=3.0, dist_52w_high_pct=-2.0, pe_ratio=20.0,
                rev_growth_pct=10.0, debt_to_equity=0.5, roe_pct=20.0, earnings_15d="YO'Q (30k)", rsi14=55.0,
                rel_volume=1.1, stop_loss=95.0, stop_pct=5.0, ema20_support=98.0,
                entry_advice="✅ Hozir qulay ($97.00–$100.00)", breakeven_price=105.0, take_profit=110.0,
                target_pct=10.0, rr_ratio=2.0, shares=5, position_value=500.0, risk_usd=25.0,
                bt_win_rate=55.0, bt_profit_factor=1.5, bt_trades=20, entry_price=100.0)
    base.update(kw)
    return scanner.CandidateResult(**base)


def _msg(results, single=None, paper=False):
    return "\n".join(scanner.build_telegram_messages(
        results, 100, 10, 10000.0, 0.01, 1.0, "bozor", "all", single_ticker=single, paper=paper))


def test_buy_signal_requires_strong_entry_and_shares():
    assert scanner.is_buy_signal(_cand())
    assert not scanner.is_buy_signal(_cand(shares=0))
    assert not scanner.is_buy_signal(_cand(signal="KUZATUV"))
    assert not scanner.is_buy_signal(_cand(signal="KUTISH", total_score=99))


def test_blocked_signal_is_not_shown_as_trade_plan():
    r = _cand()
    scanner.block_new_orders([r], "holat xatosi")
    txt = _msg([r])
    assert "Faqat tahlil — xarid signali emas" in txt
    assert "signal bekor: holat xatosi" in txt
    assert "Stop-Loss:" not in txt and "Hajm:" not in txt and "Hozir qulay" not in txt
    assert "TAVSIYALAR" not in txt and "xarid signali yo‘q" in txt
    assert "brokeringizda" not in txt


def test_watch_ticker_with_shares_in_old_modes_is_not_buy():
    # v2/eski rejimda KUZATUV ham hajm oladi; hisobot uni xarid deb ko'rsatmasligi kerak.
    txt = _msg([_cand(signal="KUZATUV", total_score=65)], single="AAA")
    assert "xarid signali emas" in txt
    assert "Hozir qulay" not in txt and "Hajm:" not in txt
    assert "savdo rejasi emas" in txt


def test_real_buy_signal_keeps_full_plan():
    txt = _msg([_cand()])
    assert "✅ <b>Xarid signali</b>" in txt
    assert "Stop-Loss:" in txt and "Hajm: <b>5 dona</b>" in txt
    assert "TAVSIYALAR" in txt


def test_mixed_list_counts_buy_signals_in_title():
    txt = _msg([_cand(ticker="AAA"), _cand(ticker="BBB", shares=0, size_note="signal bekor: x")], paper=True)
    assert "Xarid signali: 1 ta; qolgan 1 tasi faqat tahlil." in txt
    assert txt.count("✅ <b>Xarid signali</b>") == 1


def test_high_score_non_buy_gets_no_green_badge():
    txt = _msg([_cand(signal="KUZATUV", shares=0, total_score=95, decision_reason="tarixiy dalil zaif")])
    assert "🟢" not in txt
    assert "tarixiy dalil zaif" in txt
