"""
log_utils.py

This sets up the system's logging behavior. It ensures that print statements and warnings are saved to a debug file.

Dependencies:
    - logging

Usage:
    Import the module and use the functions such as configure_logging as needed.

Theme of this file:
This file contains broad utilities. Any function here should be self-contained and avoid importing from the rest of the codebase. If you need codebase-specific logic, please place it in the relevant folder instead.
"""

import logging


def configure_logging(log_file):
    """
    Configure and return a dedicated, non-propagating logger that writes to a file.

    The logger:
      - uses the name "custom_logger_for_rr_only"
      - logs at DEBUG level
      - writes to `log_file` in append mode
      - formats records as: "%(asctime)s - %(levelname)s - %(message)s"
      - does not propagate to parent loggers

    Parameters
    ----------
    log_file : str or os.PathLike
        Path to the log file to write messages.

    Returns
    -------
    logging.Logger
        The configured logger instance.
    """
    rr_logger = logging.getLogger("custom_logger_for_rr_only")
    rr_logger.setLevel(logging.DEBUG)

    file_handler = logging.FileHandler(log_file, mode='a')
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)

    rr_logger.addHandler(file_handler)
    rr_logger.propagate = False  # dont propagate logs from underlying qick package

    return rr_logger
