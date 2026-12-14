"""
time_of_flight_plotting.py

This takes raw digitizer data and plots it like an oscilloscope. Use it to align pulse delays.

Dependencies:
    - datetime, matplotlib, numpy, os

Usage:
    Import the module and use the functions such as plot_time_of_flight, avg as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import datetime

def plot_time_of_flight(qubit_index, prog, sys_config, iq_list, config=None, title=None,
                        system_config=None, save_figs=False, outerFolder=None,
                        round_num=0, expt_name="tof"):
    """
    Plot time-of-flight readout traces for one or more channels, compute phase offsets
    and average IQ/magnitude values at three key points, and optionally save the figures.

    Parameters
    ----------
    qubit_index : int or str
        Index of the qubit being measured (0-based). Can also be 'All' to indicate
        all qubits.
    prog : object
        Instrument/program object providing a `get_time_axis(ro_index=...)` method
        which returns the time axis in microseconds.
    iq_list : list of ndarray
        List of shape-(N,2) arrays containing the I and Q samples for each readout
        channel.  `iq_list[i][:,0]` is I, `iq_list[i][:,1]` is Q.
    config : dict, optional
        Configuration dictionary. Must contain the key `'ro_ch'` which lists
        the readout channel indices to plot.
    title : str, optional
       Add a super-title of your choice. Otherwise uses the attenuator settings from `sys_config` for a default title.
    system_config : object, optional
        Object containing sys_configal metadata with attributes
        `DAC_attenuator1`, `DAC_attenuator2`, and `ADC_attenuator`.
    save_figs : bool, default=False
        If True, save each plot as a PNG under `outerFolder/expt_name/`.
    outerFolder : str, optional
        Base directory in which to create the sys_config subfolder
        when `save_figs=True`.
    round_num : int, default=0
        An integer round identifier, used in the saved filename.
    expt_name : str, default="tof"
        Name of the sys_config, used for the save directory and filenames.

    Returns
    -------
    average_mag_last : list of float
        The average magnitude of the last segment (last 15 points) in each channel.
    average_mag_mid : list of float
        The average magnitude at the middle three points in each channel.
    average_mag_oct : list of float
        The average magnitude at the one-eighth point (+/-1 sample) in each channel.
    dac_att1 : float or None
        `system_config.DAC_attenuator1` if `system_config` is provided, else None.
    dac_att2 : float or None
        `system_config.DAC_attenuator2` if `system_config` is provided, else None.
    adc_att : float or None
        `system_config.ADC_attenuator` if `system_config` is provided, else None.
    """
    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    # Time axis
    t = prog.get_time_axis(ro_index=0)

    # Create one row-per-channel
    fig, axes = plt.subplots(len(config['ro_ch']), 1, figsize=(12, 12))

    # Prepare storage for results
    phase_offsets = []
    average_y_mag_values_mid = []
    average_y_I_values_mid = []
    average_y_Q_values_mid = []
    average_y_mag_values_oct = []
    average_y_I_values_oct = []
    average_y_Q_values_oct = []
    average_y_mag_values_last = []
    average_y_I_values_last = []
    average_y_Q_values_last = []

    # Loop over each readout channel
    for i, ch in enumerate(config['ro_ch']):
        ax = axes[i]
        I = iq_list[i][:, 0]
        Q = iq_list[i][:, 1]
        magnitude = np.abs(I + 1j*Q)

        # Plot traces
        ax.plot(t, I, label="I")
        ax.plot(t, Q, label="Q")
        ax.plot(t, magnitude, label="Magnitude")
        ax.legend()
        ax.set_ylabel("a.u.")
        ax.set_xlabel("us")
        ax.axvline(0.75, color='r', linestyle='--')

        # Compute phase offset
        phase = np.angle((I + 1j*Q).sum(), deg=True)
        phase_offsets.append(phase)

        # Indices for three key regions
        mid = len(t) // 2
        indices_mid = [mid - 15, mid, mid + 15]
        one_eighth = len(t) // 8
        indices_oct = [one_eighth - 1, one_eighth, one_eighth + 1]
        indices_last = slice(-15, None)

        # A helper to compute means
        def avg(vals, idx):
            return np.mean(vals[idx])

        # Mid averages
        avg_i_mid  = avg(I, indices_mid)
        avg_q_mid  = avg(Q, indices_mid)
        avg_m_mid  = avg(magnitude, indices_mid)

        # One-eighth averages
        avg_i_oct  = avg(I, indices_oct)
        avg_q_oct  = avg(Q, indices_oct)
        avg_m_oct  = avg(magnitude, indices_oct)

        # Last-segment averages
        avg_i_last = avg(I, indices_last)
        avg_q_last = avg(Q, indices_last)
        avg_m_last = avg(magnitude, indices_last)

        # Store
        average_y_mag_values_mid.append(avg_m_mid)
        average_y_I_values_mid.append(avg_i_mid)
        average_y_Q_values_mid.append(avg_q_mid)

        average_y_mag_values_oct.append(avg_m_oct)
        average_y_I_values_oct.append(avg_i_oct)
        average_y_Q_values_oct.append(avg_q_oct)

        average_y_mag_values_last.append(avg_m_last)
        average_y_I_values_last.append(avg_i_last)
        average_y_Q_values_last.append(avg_q_last)

    # Optional title
    if title is None: # default titles
        if system_config is not None:
            plt.suptitle(
                f"TOF DAC_Att_1:{sys_config.DAC_attenuator1} "
                f"DAC_Att_2:{sys_config.DAC_attenuator2} "
                f"ADC_Att:{sys_config.ADC_attenuator}",
                fontsize=24, y=0.95)
        else:
            plt.suptitle(f"TOF Measurement", fontsize=24, y=0.95)
    else: # title passed by user
        plt.suptitle(title, fontsize=24, y=0.95)

    # Optional saving
    if save_figs and outerFolder is not None and sys_config is not None:
        folder = os.path.join(outerFolder, expt_name)
        os.makedirs(folder, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        tag = f"R{round_num}_Q{qubit_index}_{ts}_{expt_name}.png"
        path = os.path.join(folder, tag)
        plt.savefig(path, dpi=50)
        plt.close(fig)

    # Attenuators (if provided)
    att1 = getattr(sys_config, 'DAC_attenuator1', None)
    att2 = getattr(sys_config, 'DAC_attenuator2', None)
    att3 = getattr(sys_config, 'ADC_attenuator', None)

    return (
        average_y_mag_values_last,
        average_y_mag_values_mid,
        average_y_mag_values_oct,
        att1,
        att2,
        att3
    )