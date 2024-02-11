"""Live trading bot package -- re-exports for backward compatibility."""
from live.infra import (
    _compute_bars_held, save_state, load_state, _default_state, log_trade,
    notify, _get_discord_session, close_discord_session, shutdown_event, _handle_signal,
    load_models, STATE_FILE, TRADE_LOG, DISCORD_WEBHOOK_URL,
)
from live.exit import (
    check_exit, compute_exit_slippage, _update_auc_halt,
    _is_partial_fill, _handle_exit_result, _check_adl_ghost,
)
from live.orders import (
    execute_entry, execute_exit, LIMIT_ORDER_WAIT_S, _ORDER_TERMINAL_STATUSES,
)
from live.exchange import enforce_exchange_config, reconcile_exchange_positions
from live.data_fetch import fetch_symbol_data, _live_safe_fetch
from live.process import process_symbol
from live.bot import main, _watch_one_symbol, watch_positions