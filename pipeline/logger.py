# pipeline/logger.py
# ------------------
# Centralised logging system for the entire pipeline.
# Every module imports from here — one consistent format everywhere.

import logging
import sys
from datetime import datetime
from pathlib import Path


def get_logger(name: str, log_dir: str = "logs", level: str = "INFO") -> logging.Logger:
    """
    Creates (or retrieves) a logger with two handlers:
      - Console handler : prints to the terminal in real time
      - File handler    : saves everything to a .log file permanently

    Parameters
    ----------
    name    : name of the calling module (use __name__ when importing)
    log_dir : directory where the .log file will be saved
    level   : minimum level to display (DEBUG, INFO, WARNING, ERROR)

    Returns
    -------
    logging.Logger : configured and ready to use
    """

    # ------------------------------------------------------------------
    # 1. Create the logger
    # ------------------------------------------------------------------
    # logging.getLogger() is a registry — if a logger with this name
    # already exists, it returns the same one instead of creating a new one.
    # This avoids duplicate log lines when the same module is imported twice.
    logger = logging.getLogger(name)

    # If handlers already exist, the logger is already configured — return it.
    if logger.handlers:
        return logger

    # ------------------------------------------------------------------
    # 2. Set the minimum logging level
    # ------------------------------------------------------------------
    # Levels in order of severity:
    #   DEBUG < INFO < WARNING < ERROR < CRITICAL
    #
    # Setting INFO means DEBUG messages are silently ignored.
    # Setting DEBUG means everything is shown — useful when investigating a bug.
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # ------------------------------------------------------------------
    # 3. Define the message format
    # ------------------------------------------------------------------
    # Every log line will look like:
    #   2025-04-07 14:32:01 | INFO     | QCModule | Processing sample_001...
    #
    # %(asctime)s   → timestamp
    # %(levelname)s → INFO / WARNING / ERROR
    # %(name)s      → the module name passed to get_logger()
    # %(message)s   → the actual message
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ------------------------------------------------------------------
    # 4. Console handler — prints to terminal
    # ------------------------------------------------------------------
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(numeric_level)

    # ------------------------------------------------------------------
    # 5. File handler — saves to disk permanently
    # ------------------------------------------------------------------
    # We create the log directory if it does not exist yet.
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Each pipeline run gets its own log file with a timestamp in the name.
    # Example: logs/pipeline_20250407_143201.log
    # This way old logs are never overwritten — important for reproducibility.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"pipeline_{timestamp}.log"

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    # The file always records at DEBUG level regardless of the console level.
    # This means the file captures everything, even if the terminal only shows INFO.
    file_handler.setLevel(logging.DEBUG)

    # ------------------------------------------------------------------
    # 6. Register both handlers in the logger
    # ------------------------------------------------------------------
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger