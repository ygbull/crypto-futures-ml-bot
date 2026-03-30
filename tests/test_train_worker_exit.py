"""
Bug 1 regression: worker.main() must report failure (not success) when
load_and_train() returns None (all windows skipped / all model types failed).

Tests cover both the sequential (n_workers=1) and parallel (ProcessPoolExecutor)
code paths in training/worker.py:main().
"""
import os
import pytest
from unittest.mock import patch, MagicMock


def _run_main_with_mock(symbols, load_and_train_return, force_parallel=False):
    """Helper: run worker.main() with mocked load_and_train and environment."""
    import sys

    # Mock argparse to avoid CLI args drifting from pytest
    mock_args = MagicMock()
    mock_args.incremental = False
    mock_args.max_windows = None
    mock_args.strict = False
    mock_args.incremental_strict = False

    patches = {
        "training.worker.load_and_train": MagicMock(return_value=load_and_train_return),
    }

    # Create fake prepared parquets so symbols pass the existence check
    import tempfile, config
    from utils import symbol_to_filename
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch.object(config, "SYMBOLS", symbols), \
             patch("training.worker.PREPARED_DIR", tmpdir), \
             patch("training.worker.load_and_train", patches["training.worker.load_and_train"]), \
             patch("argparse.ArgumentParser.parse_args", return_value=mock_args):

            # Create dummy parquet files
            for s in symbols:
                fname = symbol_to_filename(s)
                open(os.path.join(tmpdir, f"{fname}.parquet"), "w").close()

            if force_parallel:
                # Force n_workers > 1 so the ProcessPoolExecutor branch is taken
                with patch("mp.cpu_count", return_value=64):
                    from training.worker import main
                    return main()
            else:
                # Force n_workers = 1 (sequential path)
                with patch("training.worker.mp") as mock_mp:
                    mock_mp.cpu_count.return_value = 2
                    from training.worker import main
                    return main()


def test_sequential_none_return_is_failure():
    """Sequential path: load_and_train returning None must land in failed, exit code 1."""
    exit_code = _run_main_with_mock(
        symbols=["TEST/USDT"],
        load_and_train_return=None,
        force_parallel=False,
    )
    assert exit_code == 1, (
        f"Expected exit code 1 (all failed) when load_and_train returns None, got {exit_code}"
    )


def test_parallel_none_return_is_failure():
    """Parallel path: future.result() returning None must land in failed, exit code 1."""
    # Mock ProcessPoolExecutor so we don't fork subprocesses.
    # The mock makes future.result() return None.
    from concurrent.futures import Future
    mock_future = Future()
    mock_future.set_result(None)  # load_and_train returns None

    mock_pool = MagicMock()
    mock_pool.__enter__ = MagicMock(return_value=mock_pool)
    mock_pool.__exit__ = MagicMock(return_value=False)

    import tempfile, config
    from utils import symbol_to_filename

    symbols = ["TEST1/USDT", "TEST2/USDT"]

    mock_args = MagicMock()
    mock_args.incremental = False
    mock_args.max_windows = None
    mock_args.strict = False
    mock_args.incremental_strict = False

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create dummy parquets
        for s in symbols:
            fname = symbol_to_filename(s)
            open(os.path.join(tmpdir, f"{fname}.parquet"), "w").close()

        # Make submit return the mock_future for each symbol
        mock_pool.submit = MagicMock(return_value=mock_future)

        with patch.object(config, "SYMBOLS", symbols), \
             patch("training.worker.PREPARED_DIR", tmpdir), \
             patch("argparse.ArgumentParser.parse_args", return_value=mock_args), \
             patch("training.worker.mp") as mock_mp, \
             patch("training.worker.ProcessPoolExecutor", return_value=mock_pool):

            # Force n_workers > 1
            mock_mp.cpu_count.return_value = 64

            from training.worker import main
            exit_code = main()

    assert exit_code == 1, (
        f"Expected exit code 1 (all failed) when future.result() returns None, got {exit_code}"
    )