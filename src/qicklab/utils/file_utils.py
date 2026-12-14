"""
file_utils.py
    File- and folder-management helpers for experiment runs and HDF5 inspection.
    These functions are self-contained and avoid importing from elsewhere.
"""

import os, datetime
import h5py
import numpy as np
import glob

from .time_utils import DATETIME_FMT

def get_h5_files_in_dirs(folder_paths):
    """
    List all `.h5` files found under the given directories (non-recursive).

    Parameters
    ----------
    folder_paths : list of str
        Directory paths to search for HDF5 files.

    Returns
    -------
    list of str
        Full paths to `.h5` files found in the provided directories.
    """
    h5_files = []
    for folder_path in folder_paths:
        h5_files.extend(glob.glob(os.path.join(folder_path, "*.h5")))
    return h5_files

def parse_single_timestamp_from_filename(path, as_datetime=False):
    """
    Extract exactly one YYYY-MM-DD_HH-MM-SS timestamp from a filename.
    Returns POSIX seconds by default; set as_datetime=True for a datetime object.
    Raises ValueError if none or more than one match is found.
    """
    name = os.path.basename(str(path))
    matches = re.findall(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", name)

    if len(matches) == 0:
        raise ValueError(f"No YYYY-MM-DD_HH-MM-SS timestamp found in filename: '{name}'")
    if len(matches) > 1:
        raise ValueError(f"Multiple timestamps found in filename '{name}': {matches}")

    ts_str = matches[0]
    ts_dt = datetime.datetime.strptime(ts_str, DATETIME_FMT)
    return ts_dt if as_datetime else ts_dt.timestamp()

def extract_substudies(base_dir, include_keywords, exclude_str="temperature_sweep"):
    """Return substudy directory names under base_dir that match any include_keywords.
       If include_keywords is empty/None, return all. Optionally exclude 'temperature_sweep', which
       conditionally filters out any substudy names that contain the phrase "temperature_sweep".
       If True, we apply said filter.
    """
    try:
        subs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    except FileNotFoundError:
        return []
    if include_keywords:
        subs = [d for d in subs if any(k in d for k in include_keywords)]
    if exclude_temp_sweeps:
        subs = [d for d in subs if exclude_str not in d.lower()]
    subs.sort()
    return subs
    
##  ================= Interfacing with H5 Files Methods ================= ##

def print_h5_contents(filename):
    """
    Print file attributes and dataset samples from an HDF5 file.

    For each top-level group, prints dataset names and values. Large arrays
    (size > 100) are truncated to a preview.

    Parameters
    ----------
    filename : str
        Path to the HDF5 file.

    Returns
    -------
    None

    Raises
    ------
    FileNotFoundError
        If `filename` does not exist.
    OSError
        If the file cannot be opened due to I/O errors.
    """
    try:
        with h5py.File(filename, 'r') as f:
            print("File Attributes:")
            # Print each file-level attribute.
            for key, value in f.attrs.items():
                print(f"  {key}: {value}")
            print("\nDataset Contents:")
            # Iterate over each group in the file.
            for key in f.keys():
                group = f[key]
                print(f"\nGroup: {key}")
                # Iterate over each dataset in the group.
                for dataset_name in group.keys():
                    dataset = group[dataset_name]
                    try:
                        data = dataset[()]
                        print(f"  Dataset: {dataset_name}")
                        # If the dataset is large, only show a sample.
                        if isinstance(data, np.ndarray) and data.size > 100:
                            print(f"    Data (sample): {data[:50]} ... (truncated)")
                        else:
                            print(f"    Data: {data}")
                    except Exception:
                        print("    Data: Could not print data")
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
    except Exception as e:
        print(f"An error occurred: {e}")
