"""
data_utils.py

This helps manage nested data structures. It is used for turning string data into numeric arrays.

Dependencies:
    - ast, numpy, re

Usage:
    Import the module and use the functions such as is_numeric_string, ensure_str, string_to_float_list, process_string_of_nested_lists, unwrap_singleton_list and others as needed.

Theme of this file:
This file contains broad utilities. Any function here should be self-contained and avoid importing from the rest of the codebase. If you need codebase-specific logic, please place it in the relevant folder instead.
"""

import re, ast
import numpy as np

## ================= String Conversion Methods ================= ##

def is_numeric_string(s):
    """
    Check if a string can be converted to a float.

    Parameters:
        s (str): The string to check.

    Returns:
        bool: True if the string is numeric, False otherwise.
    """
    try:
        float(s)
        return True
    except Exception:
        return False

def ensure_str(x):
    """
    Decode byte arrays or bytes objects into Python strings.

    If the decoded string (or strings in an array) equals "None" (after stripping whitespace),
    return None (or a list with None values). Otherwise, return the decoded value.

    Parameters:
        x (bytes, np.ndarray, or str): The input value to decode.

    Returns:
        str, None, or list: The decoded string or list of strings, or None if the string equals "None".
    """
    # Handle numpy arrays of byte strings.
    if isinstance(x, np.ndarray) and x.dtype.kind == 'S':
        if x.size == 1:
            s = x.item().decode()
            return None if s.strip() == "None" else s
        else:
            decoded = [s.decode() for s in x]
            return [None if s.strip() == "None" else s for s in decoded]
    # Handle individual bytes objects.
    elif isinstance(x, bytes):
        s = x.decode()
        return None if s.strip() == "None" else s
    elif isinstance(x, str):
        return None if x.strip() == "None" else x
    return x

def string_to_float_list(input_string):
    """
    Convert a string representation of a list into an actual list of floats.

    The function cleans the string by removing occurrences of 'np.float64' and then uses ast.literal_eval
    for safe evaluation.

    Parameters:
        input_string (str): String representation of a list (e.g., "[1, 2, 3]").

    Returns:
        list or None: A list of floats if successful, otherwise None.
    """
    try:
        # Remove 'np.float64(' and ')' from the string.
        cleaned_string = input_string.replace('np.float64(', '').replace(')', '')
        # Safely evaluate the string into a Python list.
        float_list = ast.literal_eval(cleaned_string)
        return [float(x) for x in float_list]
    except Exception as e:
        print("Error: Invalid input string format. It should be a string representation of a list of numbers.", e)
        return None

def process_string_of_nested_lists(data):
    """
    Convert a string representing nested lists of numbers into a list of lists of floats.

    The function cleans the string by removing newline characters and extra whitespace,
    then uses regular expressions to extract the nested lists.

    Parameters:
        data (str): String representing nested lists (e.g., "[[1.0, 2.0], [3.0, 4.0]]").

    Returns:
        list: A list of lists of floats.
    """
    # Remove newline characters.
    data = data.replace('\n', '')
    # Remove extra whitespace within the brackets.
    data = re.sub(r'\s*\[(\s*.*?\s*)\]\s*', r'[\1]', data)
    data = data.replace('[ ', '[').replace('[ ', '[').replace('[ ', '[')
    # Keep only allowed characters.
    cleaned_data = ''.join(c for c in data if c.isdigit() or c in ['-', '.', ' ', 'e', '[', ']'])
    # Pattern to match content within square brackets.
    pattern = r'\[(.*?)\]'
    matches = re.findall(pattern, cleaned_data)
    result = []
    for match in matches:
        try:
            # Convert space-separated numbers to floats.
            numbers = [float(x.strip('[]').replace("'", "").replace("  ", ""))
                       for x in match.split() if x]
        except Exception as e:
            print("Error parsing nested list:", e)
            numbers = []
        result.append(numbers)
    return result

##  ================= List & Dict Manipulation Methods ================= ##

def unwrap_singleton_list(val):
    """
    If val is a list containing exactly one element that is also a list,
    return that inner list. Otherwise, return val unchanged.
    """
    if isinstance(val, list) and len(val) == 1 and isinstance(val[0], list):
        return val[0]
    return val

def create_data_dict(keys, save_r, qs):
    return {Q: {key: np.empty(save_r, dtype=object) for key in keys} for Q in range(len(qs))}

def remove_none_values(y_vals, x_vals, additional=None):
    """
    Remove None values from a list along with their corresponding x-values and dates.

    Parameters
    ----------
    y_vals : list
        List of y-values which may include None entries.
    x_vals : list
        List of x-values corresponding to y_vals.
    dates : list
        List of date values corresponding to y_vals.

    Returns
    -------
    tuple of lists
        Three lists corresponding to y_vals, x_vals, and dates with the None values removed.

    Raises
    ------
    ValueError
        If the input lists do not have the same length.
    """
    if additional is not None:
        if not (len(y_vals) == len(x_vals) == len(additional)):
            raise ValueError("All lists must have the same length")

        # Filter out None values and their corresponding elements.
        filtered_data = [(x, y, z) for x, y, z in zip(y_vals, x_vals, additional) if x is not None]

        # Unzip to separate the lists.
        filtered_list1, filtered_list2, filtered_list3 = zip(*filtered_data) if filtered_data else ([], [], [])

        return list(filtered_list1), list(filtered_list2), list(filtered_list3)
    else:
        if not (len(y_vals) == len(x_vals)):
            raise ValueError("All lists must have the same length")

            # Filter out None values and their corresponding elements.
        filtered_data = [(x, y) for x, y in zip(y_vals, x_vals) if x is not None]

        # Unzip to separate the lists.
        filtered_list1, filtered_list2 = zip(*filtered_data) if filtered_data else ([], [])

        return list(filtered_list1), list(filtered_list2)




