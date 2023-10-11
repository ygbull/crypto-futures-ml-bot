"""Tests for backtest_portfolio.py bug fixes."""
import os


def test_gap_days_do_not_produce_zero_returns():
    """Bug 5: The daily return tracking loop must NOT update prev_day_equity
    inside the while loop, which would produce artificial zero-return entries
    on gap days, diluting vol estimates and inflating position sizes up to 2x."""
    portfolio_path = os.path.join(os.path.dirname(__file__), '..', 'backtest_portfolio.py')
    with open(portfolio_path) as f:
        src = f.read()

    # The buggy pattern is: while loop with prev_day_equity = equity INSIDE the loop
    # After fix: prev_day_equity should only be updated ONCE per gap, outside the while
    # Check that there's no while loop containing both daily_portfolio_returns.append
    # and prev_day_equity = equity (which causes zero returns on subsequent days)
    lines = src.split('\n')
    in_while_loop = False
    has_append_in_while = False
    has_prev_update_in_while = False
    while_indent = 0

    for line in lines:
        stripped = line.strip()
        if stripped.startswith('while day') and 'current_day' in stripped:
            in_while_loop = True
            while_indent = len(line) - len(line.lstrip())
            has_append_in_while = False
            has_prev_update_in_while = False
            continue

        if in_while_loop:
            # Check if we've left the while block (dedented)
            if stripped and not stripped.startswith('#'):
                current_indent = len(line) - len(line.lstrip())
                if current_indent <= while_indent:
                    in_while_loop = False
                    continue

            if 'daily_portfolio_returns.append' in stripped:
                has_append_in_while = True
            if 'prev_day_equity' in stripped and '=' in stripped and 'equity' in stripped:
                has_prev_update_in_while = True

    assert not (has_append_in_while and has_prev_update_in_while), (
        "Bug 5: backtest_portfolio.py has prev_day_equity = equity INSIDE the "
        "while day loop. This produces artificial zero-return entries on gap days, "
        "diluting vol estimates and inflating position sizes up to 2x."
    )