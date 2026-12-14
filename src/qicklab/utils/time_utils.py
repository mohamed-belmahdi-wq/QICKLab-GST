"""
time_utils.py

This is a collection of tools for swapping between unix timestamps and readable dates.

Dependencies:
    - datetime, numpy, time

Usage:
    Import the module and use the functions such as datetime_to_unix, unix_to_datetime, safe_convert_timestamp, get_abs_min, convert_datetimes_to_seconds as needed.

Theme of this file:
This file contains broad utilities. Any function here should be self-contained and avoid importing from the rest of the codebase. If you need codebase-specific logic, please place it in the relevant folder instead.
"""

import time, datetime
import numpy as np

DATETIME_FMT = "%Y-%m-%d_%H-%M-%S"

def datetime_to_unix(dt):
    """
    Convert a Python datetime to a Unix timestamp (seconds since epoch).

    Parameters
    ----------
    dt : datetime.datetime
        A timezone-aware or naive datetime object.

    Returns
    -------
    int
        Integer Unix timestamp.
    """
    unix_timestamp = int(dt.timestamp())
    return unix_timestamp


def unix_to_datetime(unix_timestamp):
    """
    Convert a Unix timestamp to a Python datetime (local time).

    Parameters
    ----------
    unix_timestamp : int or float
        Seconds since Unix epoch.

    Returns
    -------
    datetime.datetime
        Corresponding datetime object.
    """
    dt = datetime.datetime.fromtimestamp(unix_timestamp)
    return dt


def safe_convert_timestamp(ts):
    """
    Safely convert a numeric timestamp to datetime, returning None on failure.

    Handles NaN values and any exceptions during conversion.

    Parameters
    ----------
    ts : float or int
        Seconds since Unix epoch; may be NaN.

    Returns
    -------
    datetime.datetime or None
        Converted datetime if successful; otherwise None.
    """
    try:
        # If ts is NaN, return None instead of trying to convert it.
        if np.isnan(ts):
            return None
        return datetime.datetime.fromtimestamp(ts)
    except Exception:
        return None


def get_abs_min(start_time, dates):
    """
    Compute absolute elapsed time in minutes from a start time.

    Parameters
    ----------
    start_time : datetime.datetime
        Reference start time.
    dates : iterable of datetime.datetime
        Sequence of datetimes to convert.

    Returns
    -------
    list
        List of NumPy scalar floats (minutes) for each element in `dates`.
    """
    abs_min = []
    for date in dates:
        abs_min.append(np.array((date - start_time).total_seconds()) / 60)
    return abs_min


def convert_datetimes_to_seconds(dt_objs):
    """
    Convert a sorted list of datetimes to seconds relative to the first timestamp.

    Parameters
    ----------
    dt_objs : list of datetime.datetime
        Sorted list of datetime objects.

    Returns
    -------
    numpy.ndarray
        Array of time values in seconds relative to the first timestamp.
    """
    t0 = dt_objs[0]
    return np.array([(t - t0).total_seconds() for t in dt_objs])
