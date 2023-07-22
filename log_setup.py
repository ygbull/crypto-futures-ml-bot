import logging
import sys
from logging.handlers import RotatingFileHandler


def setup_logging(log_dir: str = "logs", level: str = "INFO"):
    """Configure root logger with console + rotating file output."""
    fmt = "%(asctime)s %(levelname)-5s %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    root = logging.getLogger()
    root.setLevel(getattr(logging, level))

    # Console handler (captured by Docker)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root.addHandler(console)

    # Rotating file handler
    fh = RotatingFileHandler(
        f"{log_dir}/bot.log", maxBytes=10_000_000, backupCount=5
    )
    fh.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root.addHandler(fh)