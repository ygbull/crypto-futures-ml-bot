"""Live trading bot -- thin wrapper for backward compatibility."""
import asyncio
from risk import compute_kelly_fraction, compute_vol_scale, compute_dd_scale, compute_mtm_equity
from live import (
    _compute_bars_held, save_state, load_state, _default_state, log_trade,
    notify, _get_discord_session, close_discord_session, shutdown_event, _handle_signal,
    load_models, STATE_FILE, TRADE_LOG, DISCORD_WEBHOOK_URL,
    check_exit, compute_exit_slippage, _update_auc_halt,
    _is_partial_fill, _handle_exit_result, _check_adl_ghost,
    execute_entry, execute_exit, LIMIT_ORDER_WAIT_S, _ORDER_TERMINAL_STATUSES,
    enforce_exchange_config, reconcile_exchange_positions,
    process_symbol, fetch_symbol_data, _live_safe_fetch,
    main, _watch_one_symbol, watch_positions,
)

if __name__ == "__main__":
    asyncio.run(main())