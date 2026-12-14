"""
datafile_tools.py

This contains the functions for reading and writing data into HDF5 files. It ensures that arrays are saved correctly.

Dependencies:
    - ast, datetime, h5py, numpy, os, time, utils

Usage:
    Import the module and use the functions such as create_h5_dataset, save_to_h5, find_h5_files, load_h5_data, process_h5_data and others as needed.

Theme of this file:
This file handles reading/writing of data sets. If you want to add visualization, please go to src/qicklab/analysis/plotting. For hardware-level code, please go to src/qicklab/hardware.
"""

import os, h5py
import time, datetime
import numpy as np
import ast

from ..utils.data_utils import unwrap_singleton_list
from ..utils.time_utils import DATETIME_FMT

def create_h5_dataset(name, value, group):
    """
    Create a dataset inside an HDF5 group, coercing common types to HDF5-safe arrays.

    Behavior
    --------
    - Scalars are wrapped into length-1 arrays.
    - `datetime.datetime` and `numpy.datetime64` values (1D/2D) are converted to
      Unix seconds (ints); higher dimensions raise.
    - Lists/arrays are cast to NumPy arrays with the inferred scalar dtype.
    - Strings are written as string arrays (warns).
    - Dicts and None are rejected.

    Parameters
    ----------
    name : str
        Dataset name.
    value : Any
        Data to write (scalar, list/tuple, np.ndarray, datetime-like).
    group : h5py.Group
        Target HDF5 group.

    Returns
    -------
    numpy.ndarray
        The array actually written (after coercion).

    Raises
    ------
    ValueError
        If `name` is not a string, `value` is None, `value` is a dict,
        datetime dimensionality > 2, or scalar is NoneType.
    """
    ## Check that name/value are alright
    if (type(name)!=type("")) or (value is None):
        raise ValueError("name must be a string and value cannot be NoneType")
        return -1

    ## Check that we aren't trying to save a dictionary directly
    if isinstance(value, dict):
        raise ValueError("Cannot create a dataset directly from a dictionary.")
        return -1

    ## Get the shape of the data
    datashape = np.shape(value)
    testval   = value

    ## This is a scalar value
    if len(datashape)==0:
        ## Save the numpy array of the data we want to write to h5
        datatype  = type(testval)
        writedata = np.array([value]).astype(datatype)

    ## This is a list/tuple/np.array (this is mutually exclusive so elif not needed)
    if len(datashape)>0:
        ## Note that casting a list of lists, or a list of tuples to an np array just works
        ## and the resulting type is np.ndarray
        ## Also if you have an np.ndarray and you re-cast it to an np.ndarray, it does nothing
        ## Now we will loop over the shape of the data to pull out the first scalar value, for which
        ## we will check its type
        for i in np.arange(len(datashape)):
            testval = testval[0]

        ## Get the type of scalar data and create a numpy array from the input value
        ## forcing it to be the correct datatype
        datatype  = type(testval)

        if datatype == datetime.datetime:
            ## Do something
            if len(datashape)==1:
                value = [time.mktime(vdt.timetuple()) for vdt in value]
                datatype = type(value[0])
            if len(datashape)==2:
                value = [ [time.mktime(vdt.timetuple()) for vdt in inner] for inner in value]
                datatype = type(value[0][0])
            if len(datashape)>2:
                raise ValueError("The dimensionality of datetime data too high. Max 2D.")
                return -1
        elif datatype == np.datetime64:
            ## Do something else
            if len(datashape)==1:
                value = [vdt64.astype('datetime64[s]').astype('int64') for vdt64 in value]
                datatype = type(value[0])
            if len(datashape)==2:
                value = [ [vdt64.astype('datetime64[s]').astype('int64') for vdt64 in inner] for inner in value]
                datatype = type(value[0][0])
            if len(datashape)>2:
                raise ValueError("The dimensionality of datetime data too high. Max 2D.")
                return -1
        elif datatype == type(None):
            raise ValueError("The scalar data type is NoneType, skipping the write.")
            return -1

        ## Save the numpy array of the data we want to write to h5
        writedata = np.array(value).astype(datatype)

    ## Show the user a warning if for some reason the data is being saved as a string
    if datatype == type(""):
         print("WARNING: Writing data for "+name+" as a string. Check that this is intended!")

    ## Now try to write the data
    try:
        group.create_dataset(name, data=writedata)
    except Exception as e:
        print("Error: ",e)
        return -1

    return writedata


def save_to_h5(data, outer_folder_expt, data_type, batch_num, save_r):
    """
    Save per-qubit results to a timestamped HDF5 file.

    Structure
    ---------
    File path: `<outer_folder_expt>/<YYYY-MM-DD_HH-MM-SS>_{data_type}_results_batch_{batch_num}_Num_per_batch{save_r}.h5`

    Top-level file attributes:
      - `datestr`
      - `{data_type}_results_batch`
      - `num_per_batch`

    Per-qubit groups:
      - One group per qubit named `"Q{index+1}"`, with datasets created via `create_h5_dataset`.

    Parameters
    ----------
    data : dict
        Nested mapping `{qubit_index: {dataset_name: value, ...}}`.
    outer_folder_expt : str or os.PathLike
        Destination directory (created if needed).
    data_type : str
        Label written into the filename and file attributes.
    batch_num : int or str
        Batch identifier written into the filename and file attributes.
    save_r : int or str
        Replication factor recorded in attributes (e.g., items per batch).

    Returns
    -------
    None
    """
    # Ensure the output directory exists.
    os.makedirs(outer_folder_expt, exist_ok=True)
    # Create a formatted datetime string for uniqueness.
    formatted_datetime = datetime.datetime.now().strftime(DATETIME_FMT)
    # Construct the filename with provided parameters.
    h5_filename = os.path.join(outer_folder_expt,
                               f"{formatted_datetime}_{data_type}_results_batch_{batch_num}_Num_per_batch{save_r}.h5")

    # Write the data to the HDF5 file.
    with h5py.File(h5_filename, 'w') as f:
        # Store file-level attributes.
        f.attrs['datestr'] = formatted_datetime
        f.attrs[f'{data_type}_results_batch'] = batch_num
        f.attrs['num_per_batch'] = save_r
        # Iterate over each qubit's data.
        for QubitIndex, qubit_data in data.items():
            # Create a group for each qubit (named Q1, Q2, etc.)
            group = f.create_group(f'Q{QubitIndex + 1}')
            # Create datasets within the qubit group.
            for key, value in qubit_data.items():
                create_h5_dataset(key, value, group)

    return h5_filename


def find_h5_files(basepath, dataset, expt_name, folder="study_data", qubit_index=None, verbose=False):
    """
    Locate HDF5 files produced by a given experiment in a dataset folder.

    By default, looks in: `<basepath>/<dataset>/<folder>/Data_h5/<expt_name>/`.
    Optionally filters out files that appear not to contain data for a specific qubit index
    by checking for presence of `"Q{index+1}"` and a non-NaN `Dates` entry.

    Parameters
    ----------
    basepath : str or os.PathLike
        Root path containing datasets.
    dataset : str
        Dataset folder name (timestamped).
    expt_name : str
        Experiment name subfolder under `Data_h5`.
    folder : str, optional
        High-level folder under the dataset (default `"study_data"`).
    qubit_index : int or None, optional
        If provided, filter out files without that qubit's key or with NaN `Dates`.
    verbose : bool, optional
        If True, print the directory path and kept filenames.

    Returns
    -------
    tuple
        `(h5_files, data_path, count)` where:
          - `h5_files` : list of str, kept filenames (not full paths)
          - `data_path` : str, directory that contains the files
          - `count` : int, number of files kept
    """
    data_path = os.path.join(basepath, dataset, folder, "Data_h5", expt_name)
    h5_files = np.sort(os.listdir(data_path)).tolist()

    ## Now remove files that don't have data for the specified qubit index
    if qubit_index is not None:
        bad_files = []
        for h5file in h5_files:
            Qkey = "Q"+str(1+int(qubit_index))
            ## Open the file for pulling the data
            with h5py.File(os.path.join(data_path,h5file), 'r') as f:
                if Qkey not in f.keys():
                    ## This file does not contain the qubit key at all
                    bad_files.append(h5file)
                    continue
                if np.isnan(f[Qkey]['Dates'][:][0]):
                    ## This file has no data for this qubit
                    bad_files.append(h5file)
        h5_files = [item for item in h5_files if item not in bad_files] # previously used: [item for item in set(h5_files)-set(bad_files)], but this does not preserve sorting

    if verbose:
        print(data_path)
        for f in h5_files: print("",f)
    return h5_files, data_path, len(h5_files)


def load_h5_data(filename, data_type, save_r=1, target_field_list=None):
    """
    Load selected fields from an HDF5 results file into a nested dictionary.

    Expected layout
    ---------------
    - Top-level groups: `"Q{index+1}"` per qubit.
    - Within each group: datasets; a subset is selected based on `data_type`.

    Supported `data_type` keys and their fields:
      - "Res":      ['freq_pts', 'freq_center', 'Amps', 'Found Freqs'] + globals
      - "QSpec":    ['I','Q','Frequencies','I Fit','Q Fit','Recycled QFreq','P','Gain Sweep'] + globals
      - "Ext_QSpec":['I','Q','Frequencies'] + globals
      - "Rabi":     ['I','Q','Gains','Fit'] + globals
      - "SS":       ['Fidelity','Angle','I_g','Q_g','I_e','Q_e'] + globals
      - "T1":       ['T1','Errors','I','Q','Delay Times','Fit'] + globals
      - "T2":       ['T2','Errors','I','Q','Delay Times','Fit'] + globals
      - "T2E":      ['T2E','Errors','I','Q','Delay Times','Fit'] + globals
      - "stark2D":  ['I','Q','Qu Frequency Sweep','Res Gain Sweep'] + globals
      - "starkSpec":['I','Q','P','shots','Gain Sweep'] + globals
      - "RabiPopMeas":
                    ['Qfreq_ge','I1','Q1','Gains1','Fit1','I2','Q2','Gains2','Fit2',
                     'Pulse Sequence 1 Label','Pulse Sequence 2 Label'] + globals

    Global fields appended to each list: ['Dates','Round Num','Batch Num','Exp Config','Syst Config']

    Parameters
    ----------
    filename : str or os.PathLike
        Path to the HDF5 file.
    data_type : str
        One of the supported types listed above.
    save_r : int, optional
        Replication factor; each loaded dataset is repeated `save_r` times and
        passed through `unwrap_singleton_list` for shape normalization.
    target_fields : list of str, optional
        Used if datatype is not an in-built one. These are the fields that the
        data scraper will try to extract within this datatype. If this list is not 
        provided, you will get an error. It must be provided if datatype is not in-built

    Returns
    -------
    dict
        Nested mapping `{data_type: {qubit_index: {field: value, ...}}}`.

    Raises
    ------
    ValueError
        If `data_type` is unsupported.
    """
    data = {data_type: {}}  # Initialize the main output dictionary with the data_type.

    ## Define the target data fields, necessary if by-shot data is saved
    ## >TODO< Is this limiting if people want to try to make new data structures
    ## outside of qicklab? If I define new stuff outside of qicklab will this function
    ## not work for me? I think I implemented a fix for this below
    global_fields = ['Dates', 'Round Num', 'Batch Num', 'Exp Config', 'Syst Config']
    target_fields = {
        "Res": ['freq_pts', 'freq_center', 'Amps', 'Found Freqs']+global_fields,
        "rspec_jcrun7": ['freq_sweep','gain_sweep','I','Q','temperature','fR','Ql','Qi','Qc']+global_fields,
        "timestream_jcrun7": ['freq','t_cuts','pulse_cuts','counts','bin_edges'] + global_fields,
        "QSpec": ['I', 'Q', 'Frequencies', 'I Fit', 'Q Fit', 'Recycled QFreq', 'P', 'Gain Sweep']+global_fields,
        "Ext_QSpec": ['I', 'Q', 'Frequencies']+global_fields,
        "Rabi": ['I', 'Q', 'Gains', 'Fit']+global_fields,
        "SS": ['Fidelity', 'Angle', 'I_g', 'Q_g', 'I_e', 'Q_e']+global_fields,
        "T1": ['T1', 'Errors', 'I', 'Q', 'Ishots', 'Qshots','Delay Times', 'Fit']+global_fields,
        "T2": ['T2', 'Errors', 'I', 'Q', 'Delay Times', 'Fit']+global_fields,
        "T2E": ['T2E', 'Errors', 'I', 'Q', 'Delay Times', 'Fit']+global_fields,
        "stark2D": ['I', 'Q', 'Qu Frequency Sweep', 'Res Gain Sweep']+global_fields,
        "starkSpec": ['I', 'Q', 'P', 'shots', 'Gain Sweep']+global_fields,
        "RabiPopMeas": ['Qfreq_ge', 'I1', 'Q1', 'Gains1', 'Fit1', 'I2', 'Q2', 'Gains2', 'Fit2', 'Pulse Sequence 1 Label', 'Pulse Sequence 2 Label']+global_fields,
        "FastRelEx": ['I', 'Q', 'TLS Gain', 'TLS Detuning'] + global_fields,
    }

    ## If this is a data type that is not defined...
    if data_type not in target_fields.keys():
        ## Throw an error if no data fields have been supplied
        if target_field_list is None:
            raise ValueError(f"Unsupported data_type: {data_type}. A list of data fields must be provided via `target_field_list`")
        ## Use the user-supplied data fields
        else:
            target_fields[data_type] = [i for i in target_field_list] + global_fields


    ## Open the file for pulling the data
    with h5py.File(filename, 'r') as f:

        ## Loop over all the top-level keys in the file (i.e., Qubit index)
        for qubit_group in f.keys():

            ## Convert group name (e.g., "Q1") to a zero-based index.
            qubit_index = int(qubit_group[1:]) - 1

            qubit_data = {} ## temporary container for output

            ## Now check all the keys in this data group (i.e., for this qubit)
            for dataset_name in f[qubit_group].keys():

                if dataset_name not in target_fields[data_type]:
                    print(f"Warning: Key '{dataset_name}' for '{qubit_group}' not found in target data field list for data_type '{data_type}'. Skipping.")

                else:
                    ## Copy the H5 dataset into the temporary dictionary for this qubit
                    qubit_data[dataset_name] = unwrap_singleton_list([f[qubit_group][dataset_name][()]] * save_r)

            ## Save this qubit's full data dict to our output container
            data[data_type][qubit_index] = qubit_data

    return data


def process_h5_data(data):
    """
    Parse a bytes/str blob of whitespace-separated numeric values into floats.

    Keeps only digits, signs, dots, spaces, and 'e/E' (scientific notation),
    then splits and converts to `float`.

    Parameters
    ----------
    data : bytes or str
        Raw numeric content.

    Returns
    -------
    list of float
        Parsed numbers.

    Raises
    ------
    ValueError
        If `data` is neither bytes nor str.
    """
    # Check if the data is a byte string; decode if necessary.
    if isinstance(data, bytes):
        data_str = data.decode()
    elif isinstance(data, str):
        data_str = data
    else:
        raise ValueError("Unsupported data type. Data should be bytes or string.")

    data_str = data_str.strip().replace('\n', ' ')

    # Remove extra whitespace and non-numeric characters.
    cleaned_data = ''.join(c for c in data_str if c.isdigit() or c.lower() in ['+', '-', '.', ' ', 'e'])
    # Split into individual numbers, removing empty strings.
    numbers = [float(x) for x in cleaned_data.split() if x]
    return numbers


def get_data_field(data_dict, expt_name, qubit_idx, data_field, steps=None, reps=None, steps_first=True, verbose=False):
    """
    Extract a specific field for a given experiment/qubit from a loaded data dictionary.

    If the field is stored as bytes (legacy string-encoded arrays), it is decoded and
    parsed via `process_h5_data`. Optionally reshapes the returned array into
    `[steps, reps]` or `[reps, steps]`.

    Parameters
    ----------
    data_dict : dict
        Nested dictionary as returned by `load_h5_data` (or equivalent structure).
    expt_name : str
        Top-level experiment key (e.g., "Rabi", "T1").
    qubit_idx : int
        Zero-based qubit index.
    data_field : str
        Dataset key to fetch (e.g., "I", "Q", "Frequencies", "Delay Times").
    steps : int or None, optional
        Number of sweep steps (for reshaping).
    reps : int or None, optional
        Number of repetitions/averages (for reshaping).
    steps_first : bool, optional
        If True, reshape to `[steps, reps]`; otherwise `[reps, steps]`.
    verbose : bool, optional
        If True, print the inferred shape and dtype before returning.

    Returns
    -------
    numpy.ndarray
        The requested field, optionally reshaped.

    Raises
    ------
    KeyError
        If the requested keys are not present.
    """
    ## Pull the field of interest out of the full dictionary
    data = data_dict[expt_name][int(qubit_idx)][data_field]

    ## Determine shape and type of the data that we want to return
    datashape = np.shape(data)
    testval   = data
    for i in np.arange(len(datashape)):
        testval = testval[0]
    datatype  = type(testval)

    if verbose: print(data_field, datashape, datatype)

    ## If this is the old format for data, handle the string and get an array
    if datatype == np.bytes_:
        ## De-dimensionalize the data since the structure is strange
        for i in np.arange(len(datashape)):
            data = data[0]
        if data_field == 'Exp Config' or data_field == 'Sys Config':
            data = ast.literal_eval(data.decode())
            return data
        else:
            data = process_h5_data(data.decode())
        # data = process_h5_data(data_dict[expt_name][int(qubit_idx)].get(data_field, [])[0][0].decode())
    ## Otherwise, it should already be an np array not some string

    ## Now reshape the data if requested
    if (reps is not None) and (steps is not None):
        if steps_first: return np.array(data).reshape([steps, reps])
        else: return np.array(data).reshape([reps, steps])
    else:
        return np.array(data)
