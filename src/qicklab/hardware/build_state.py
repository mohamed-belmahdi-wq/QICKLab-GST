"""
build_state.py

This script builds the dictionaries that keep track of qubit and readout settings. It organizes the current state of the fridge before starting sequences.

Dependencies:
    - copy

Usage:
    Import the module and use the functions such as add_qubit_channel, add_readout_cfg, add_qubit_cfg, qubit_state, all_qubit_state as needed.

Theme of this file:
This file is reserved for lab instrumentation control code. If you want to do analysis, please go to src/qicklab/analysis. For plotting scripts, please go to src/qicklab/analysis/plotting.
"""

import copy


# Add DAC and ADC Channels
def add_qubit_channel(system_config, QubitIndex, var=["qubit_ch", "qubit_ampl_ch", "res_ch", "ro_ch", "qubit_ch_ef"]):
    """
    Extract and inject per-qubit channel fields from `system_config.hw_cfg`.

    For each key in `var`, this reads the value at index `QubitIndex`
    from the list/array stored under that key and updates the returned
    dictionary so that the key maps to the selected per-qubit value.

    Parameters
    ----------
    system_config : object
        An object with attribute `hw_cfg` (dict-like) whose entries for
        the keys in `var` are indexable sequences over qubits.
    QubitIndex : int
        Zero-based qubit index to select.
    var : list of str, optional
        Keys in `hw_cfg` to extract for the selected qubit.

    Returns
    -------
    dict
        A deep-copied and updated `hw_cfg` dict where each key in `var`
        is set to the value specific to `QubitIndex`.
    """
    hw_config = copy.deepcopy(system_config.hw_cfg)
    for Index in var:
        value = hw_config[Index][QubitIndex]
        hw_config.update([(Index, value)])
    return hw_config


# Add Readout Parameters
def add_readout_cfg(system_config, var):
    """
    Extract and (re)apply selected readout fields from `system_config.readout_cfg`.

    This copies `readout_cfg` and, for each key in `var`, sets the same key
    in the returned dict to the existing value from `readout_cfg`.

    Parameters
    ----------
    system_config : object
        An object with attribute `readout_cfg` (dict-like).
    var : list of str
        Readout configuration keys to include.

    Returns
    -------
    dict
        A deep-copied `readout_cfg` containing at least the keys in `var`.
    """
    readout_config = copy.deepcopy(system_config.readout_cfg)
    for Index in var:
        value = readout_config[Index]
        readout_config.update([(Index, value)])
    return readout_config


# Add Qubit Frequency and Constant Drive Gain Parameters
def add_qubit_cfg(system_config, QubitIndex, var):
    """
    Extract and inject per-qubit parameters from `system_config.qubit_cfg`.

    For each key in `var`, this reads the value at index `QubitIndex`
    from the list/array stored under that key and updates the returned
    dictionary so that the key maps to the selected per-qubit value.

    Parameters
    ----------
    system_config : object
        An object with attribute `qubit_cfg` (dict-like) whose entries for
        the keys in `var` are indexable sequences over qubits.
    QubitIndex : int
        Zero-based qubit index to select.
    var : list of str
        Keys in `qubit_cfg` to extract for the selected qubit.

    Returns
    -------
    dict
        A deep-copied and updated `qubit_cfg` dict where each key in `var`
        is set to the value specific to `QubitIndex`.
    """
    qubit_config = copy.deepcopy(system_config.qubit_cfg)
    for Index in var:
        value = qubit_config[Index][QubitIndex]
        qubit_config.update([(Index, value)])
    return qubit_config


# Build a Single Qubit State Dictionary
def qubit_state(system_config, QubitIndex):
    """
    Build a merged configuration dictionary for a single qubit.

    This composes:
      - hardware channel selections from :func:`add_qubit_channel`
      - readout configuration from :func:`add_readout_cfg`
      - per-qubit parameters from :func:`add_qubit_cfg`

    Parameters
    ----------
    system_config : object
        Composite config object with attributes `hw_cfg`, `readout_cfg`, and `qubit_cfg`.
    QubitIndex : int
        Zero-based qubit index to build the state for.

    Returns
    -------
    dict
        A dictionary containing the merged fields for the specified qubit.
    """
    hw_cfg = add_qubit_channel(system_config, QubitIndex)
    readout_cfg = add_readout_cfg(system_config, QubitIndex)
    qubit_cfg = add_qubit_cfg(system_config, QubitIndex)
    return {**hw_cfg, **readout_cfg, **qubit_cfg}


def all_qubit_state(system_config, num_qubits):
    """
    Build merged configuration dictionaries for all qubits.

    Parameters
    ----------
    system_config : object
        Composite config object with attributes `hw_cfg`, `readout_cfg`, and `qubit_cfg`.
    num_qubits : int
        Total number of qubits to include.

    Returns
    -------
    dict
        A dictionary mapping `"Q{index}"` to the per-qubit merged state dictionary.
    """
    state = {}
    for QubitIndex in range(num_qubits):
        Qi_state = copy.deepcopy(qubit_state(system_config, QubitIndex))
        state.update([("Q" + str(QubitIndex), Qi_state)])
    return state
