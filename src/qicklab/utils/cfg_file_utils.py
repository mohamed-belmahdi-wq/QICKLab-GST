"""
cfg_file_utils.py

This takes Python configuration dictionaries and stores them as HDF5 attributes. It ensures configuration settings are preserved.

Dependencies:
    - h5py, numpy, os

Usage:
    Import the module and use the functions such as save_config, load_config, convert_for_hdf5, mask_gain_res as needed.

Theme of this file:
This file contains broad utilities. Any function here should be self-contained and avoid importing from the rest of the codebase. If you need codebase-specific logic, please place it in the relevant folder instead.
"""

import os
import h5py
import numpy as np


def save_config(sys_config, expt_cfg, outerFolder_expt):
    """
    Save system and experiment configuration dictionaries to HDF5 files.

    The function writes two files under:
        <outerFolder_expt>/Data_h5/configs/
            - sys_config.h5
            - expt_cfg.h5

    Prior to writing, both dictionaries are recursively converted into
    HDF5-compatible types via :func:`convert_for_hdf5`. Each top-level key
    becomes a dataset whose value is stored as a string representation.

    Parameters
    ----------
    sys_config : dict
        Dictionary containing system-level configuration parameters.
    expt_cfg : dict
        Dictionary containing experiment-specific configuration parameters.
    outerFolder_expt : str or os.PathLike
        Root folder for the experiment; subfolders are created as needed.

    Returns
    -------
    None

    Notes
    -----
    - The directory structure `<outerFolder_expt>/Data_h5/configs/` is created
      if it does not already exist.
    """
    sys_config = convert_for_hdf5(sys_config)
    expt_cfg = convert_for_hdf5(expt_cfg)

    os.makedirs(outerFolder_expt, exist_ok=True)
    outerFolder_expt = os.path.join(outerFolder_expt, "Data_h5")
    os.makedirs(outerFolder_expt, exist_ok=True)
    outerFolder_expt = os.path.join(outerFolder_expt, "configs")
    os.makedirs(outerFolder_expt, exist_ok=True)

    with h5py.File(os.path.join(outerFolder_expt, "sys_config.h5"), "w") as hf:
        for key, value in sys_config.items():
            hf.create_dataset(key, data=str(value))

    with h5py.File(os.path.join(outerFolder_expt, "expt_cfg.h5"), "w") as hf:
        for key, value in expt_cfg.items():
            hf.create_dataset(key, data=str(value))


def load_config(filename='sys_config.h5', outerFolder_expt='folder_path'):
    """
    Load a configuration HDF5 file from the experiment folder.

    The function reads all top-level datasets from:
        <outerFolder_expt>/Data_h5/configs/<filename>

    and returns a dictionary mapping dataset names to their stored values.

    Parameters
    ----------
    filename : str, optional
        Name of the HDF5 file to load (default is 'sys_config.h5').
    outerFolder_expt : str or os.PathLike, optional
        Root folder for the experiment. The function expects the file under
        the 'Data_h5/configs' subdirectory (default is 'folder_path').

    Returns
    -------
    dict
        Dictionary of `{key: value}` pairs read from the HDF5 file. Values are
        returned as NumPy scalars or arrays (e.g., `numpy.bytes_`, `numpy.str_`,
        numeric dtypes) depending on how they were written. If strings were
        stored, you may need to decode/convert them (e.g., `value.decode()`).

    Raises
    ------
    FileNotFoundError
        If the target file does not exist.
    OSError
        If the file cannot be opened/read due to I/O errors.
    """
    filepath = os.path.join(outerFolder_expt, "Data_h5")
    filepath = os.path.join(filepath, 'configs')
    filepath = os.path.join(filepath, filename)
    loaded_config = {}
    with h5py.File(filepath, "r") as hf:
        for key in hf.keys():
            loaded_config[key] = hf[key][()]  # NumPy scalar or array
    return loaded_config


def convert_for_hdf5(data):
    """
    Recursively convert Python/NumPy structures into HDF5-compatible types.

    This helper ensures that common container types (dicts, lists) and NumPy
    arrays are transformed into representations that `h5py` can store. Object
    arrays (`dtype='O'`) are converted to unicode strings when possible;
    arbitrary Python objects are stringified.

    Parameters
    ----------
    data : Any
        Arbitrary Python object, often a nested combination of dicts, lists,
        NumPy arrays, and scalars.

    Returns
    -------
    Any
        Data converted into HDF5-storable types. For example:
        - dict -> dict with converted values
        - list -> list with converted elements
        - np.ndarray with dtype 'O' -> unicode string array (if convertible)
        - arbitrary Python object -> `str(object)`

    Raises
    ------
    TypeError
        If an object array or arbitrary object cannot be converted to a
        string/unicode representation suitable for HDF5.
    """
    if isinstance(data, dict):
        return {k: convert_for_hdf5(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [convert_for_hdf5(x) for x in data]
    elif isinstance(data, np.ndarray):
        if data.dtype == 'O':
            try:
                # Attempt to convert to string type. If it fails, raise an error
                return np.array(data, dtype='U')
            except Exception:
                raise TypeError(f"Cannot convert NumPy object array to HDF5-compatible type: {data}")
        else:
            return data  # Already a suitable type
    elif isinstance(data, object):  # Handles most Python objects
        try:
            return str(data)  # Convert to string
        except Exception:
            raise TypeError(f"Cannot convert object to HDF5-compatible type: {data}")
    else:
        return data


