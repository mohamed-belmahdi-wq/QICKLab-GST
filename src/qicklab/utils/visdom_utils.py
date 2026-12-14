"""
visdom_utils.py

This handles the connection to a Visdom server. It allows you to see data plots while the experiment is running.

Dependencies:
    - visdom

Usage:
    Import the module and use the functions such as check_visdom_connection as needed.

Theme of this file:
This file contains broad utilities. Any function here should be self-contained and avoid importing from the rest of the codebase. If you need codebase-specific logic, please place it in the relevant folder instead.
"""

import visdom

# visdom_utils.py

import visdom

def check_visdom_connection(live_plot: bool = False):
    """
    Fail-fast check that a Visdom server is reachable before enabling live plots.

    When `live_plot` is True, this function tries to connect to a local Visdom
    server using `visdom.Visdom().check_connection(timeout_seconds=5)`. If the
    server is not available within the timeout, it raises a RuntimeError with a
    helpful message on how to start Visdom and where to open it in the browser.

    Args:
        live_plot (bool): If False, the check is skipped. If True, verify that a
            Visdom server is running and reachable.

    Raises:
        RuntimeError: If `live_plot` is True and the Visdom server cannot be
        reached within the timeout window.

    Returns:
        None
    """
    if live_plot:
        # Check if Visdom is connected right away; otherwise, throw an error
        if not (viz := visdom.Visdom()).check_connection(timeout_seconds=5):
            raise RuntimeError(
                "Visdom server not connected! Start it by running `visdom` "
                "in a terminal, then open http://localhost:8097/ in your browser."
            )
