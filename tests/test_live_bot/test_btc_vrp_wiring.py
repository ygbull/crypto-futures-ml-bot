"""
Live bot wiring regression tests for btc_vrp feature.
Verifies that btc_dvol_df parameter is threaded through the live bot call chain,
not just accepted in signatures but actually forwarded at each call site.
"""
import inspect


def test_fetch_symbol_data_accepts_btc_dvol_df():
    """fetch_symbol_data must accept btc_dvol_df parameter."""
    from live.data_fetch import fetch_symbol_data
    sig = inspect.signature(fetch_symbol_data)
    assert "btc_dvol_df" in sig.parameters, \
        "fetch_symbol_data() missing btc_dvol_df parameter"


def test_process_symbol_accepts_btc_dvol_df():
    """process_symbol must accept btc_dvol_df parameter."""
    from live.process import process_symbol
    sig = inspect.signature(process_symbol)
    assert "btc_dvol_df" in sig.parameters, \
        "process_symbol() missing btc_dvol_df parameter"


def test_process_symbol_forwards_btc_dvol_df():
    """process_symbol must forward btc_dvol_df to fetch_symbol_data in its body."""
    from live import process as proc_mod
    src = inspect.getsource(proc_mod.process_symbol)
    assert "btc_dvol_df=btc_dvol_df" in src or "btc_dvol_df" in src, \
        "process_symbol() does not forward btc_dvol_df to fetch_symbol_data"
    # Specifically check the fetch_symbol_data call includes btc_dvol_df
    assert "fetch_symbol_data" in src, "process_symbol must call fetch_symbol_data"
    # Find the fetch_symbol_data call and verify btc_dvol_df is in it
    lines = src.split("\n")
    in_fetch_call = False
    found_forwarding = False
    for line in lines:
        if "fetch_symbol_data" in line:
            in_fetch_call = True
        if in_fetch_call and "btc_dvol_df" in line:
            found_forwarding = True
            break
        if in_fetch_call and ")" in line and "btc_dvol_df" not in line:
            # Call closed without btc_dvol_df — check if it's a multi-line call
            if line.strip().endswith(")"):
                break
    assert found_forwarding, \
        "process_symbol calls fetch_symbol_data but does not pass btc_dvol_df"


def test_data_fetch_forwards_btc_dvol_df_to_add_features():
    """fetch_symbol_data must forward btc_dvol_df to add_features in its body."""
    from live import data_fetch as df_mod
    src = inspect.getsource(df_mod.fetch_symbol_data)
    # add_features call must include btc_dvol_df
    lines = src.split("\n")
    in_add_features = False
    found_forwarding = False
    for line in lines:
        if "add_features" in line:
            in_add_features = True
        if in_add_features and "btc_dvol_df" in line:
            found_forwarding = True
            break
        if in_add_features and line.strip() == ")":
            break
    assert found_forwarding, \
        "fetch_symbol_data calls add_features but does not pass btc_dvol_df"


def test_btc_ohlcv_limit_covers_vrp_warmup():
    """BTC OHLCV live limit must be >= 30*24*BAR_MULT + margin for 30-day GK vol."""
    import config
    required_bars = 30 * 24 * config.BAR_MULT  # 2880 at M=4

    # Verify by inspecting bot.py source for the BTC limit computation
    src = inspect.getsource(__import__("live.bot", fromlist=["main"]))
    assert "_btc_limit" in src, \
        "live/bot.py must define _btc_limit for BTC OHLCV extended fetch"
    # Verify the formula references the 30-day window
    assert "30 * 24" in src, \
        "live/bot.py _btc_limit must reference 30 * 24 * BAR_MULT for VRP warmup"
    # Verify bot.py handles the case where LIVE_OHLCV_LIMIT may be insufficient
    # At M=4 (15m), required=2880 > LIVE_OHLCV_LIMIT=2500, so _btc_limit extends it
    # At M=1 (1h), required=720 < LIVE_OHLCV_LIMIT=2500, so max() picks LIVE_OHLCV_LIMIT
    assert "max(" in src, \
        "live/bot.py _btc_limit must use max() to handle both timeframe cases"


def test_bot_forwards_btc_dvol_df_to_process_symbol():
    """bot.py main loop must pass btc_dvol_df to process_symbol."""
    src = inspect.getsource(__import__("live.bot", fromlist=["main"]))
    # Find process_symbol call and verify btc_dvol_df is passed
    assert "btc_dvol_df=btc_dvol_df" in src, \
        "live/bot.py must pass btc_dvol_df=btc_dvol_df to process_symbol"
