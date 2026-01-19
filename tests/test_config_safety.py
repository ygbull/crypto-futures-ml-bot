"""Config safety tests — lightweight checks for .env.example and config defaults."""
import os


def test_env_example_strict_temporal_check_not_present_or_enabled():
    """Bug Audit 2026-04-04 Bug 4: .env.example must NOT set STRICT_TEMPORAL_CHECK=0.

    The code default in features/context.py is '1' (strict/safe). If .env.example
    overrides it to '0', users who 'cp .env.example .env' silently disable the
    temporal gap check that prevents label corruption. Either the line should be
    absent (inheriting the safe default) or explicitly set to '1'.
    """
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env.example")
    env_path = os.path.abspath(env_path)
    with open(env_path) as f:
        content = f.read()
    for line in content.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if stripped.startswith("STRICT_TEMPORAL_CHECK"):
            key, _, val = stripped.partition("=")
            assert val.strip() == "1", (
                f".env.example sets STRICT_TEMPORAL_CHECK={val.strip()} — "
                f"must be '1' or absent (code default is safe)"
            )
            return
    # Line not present at all — inherits code default '1', which is safe