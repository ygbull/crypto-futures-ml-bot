"""Unified multi-symbol portfolio backtest."""
from backtesting.candidates import precompute_candidates
from backtesting.portfolio import (
    run_portfolio_backtest,
    MAX_CONCURRENT, EQUITY_PER_TRADE, MAX_EQUITY_PER_TRADE,
    FRAC_PER_TRADE, MAX_PER_BUCKET, get_bucket,
)
from backtesting.portfolio_main import main, _print_result_block
from risk import compute_kelly_fraction, compute_vol_scale, compute_dd_scale

if __name__ == "__main__":
    main()