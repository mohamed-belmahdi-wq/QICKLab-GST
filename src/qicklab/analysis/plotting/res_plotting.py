"""
res_plotting.py

This plots swept readout signals so you can visualize the resonator's peaks and dips.

Dependencies:
    - datahandling, datetime, math, matplotlib, numpy, os

Usage:
    Import the module and use the functions such as plot_res_spectroscopy, plot_center_shift, plot_res_sweeps, plot_TWPA_gains as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import os
import math
import datetime

import numpy as np
import matplotlib.pyplot as plt

from ...datahandling.datafile_tools import DATETIME_FMT

def plot_res_spectroscopy(qubit_index, fpts, fcenter, amps, energy_transition, round_num=0, config=None, outerFolder=None,
                          system_config=None, save_figs=False, reloaded_config=None, fig_quality=100,
                          device_title_word="Resonator", xlabel="Freq (MHz)", ylabel="Amplitude (a.u.)", suptitle = None, find_min=True,
                          plot_min_line=True, include_min_in_title=True, return_min=True, fig_filename=None):
    """
    Plot spectroscopy data and optionally return the extracted resonance (minimum) frequencies.

    The function creates subplots (one per dataset in `amps`) that display amplitude versus
    frequency. For each subplot, the function calculates the frequency axis by offsetting the
    provided frequency points (`fpts`) by a center frequency. It also optionally finds the minimum
    amplitude (resonance frequency) and marks it on the plot.

    Parameters
    ----------
    qubit_index : int
        Legacy parameter used in generating a file name when saving figures.
    fpts : np.array
        Array of frequency offsets used in the sweep.
    fcenter : array-like or scalar
        Center frequency (or frequencies) for the datasets. If an array, its length should match
        the number of datasets; if scalar, it is applied to all datasets.
    amps : np.array
        2D array with shape (n_datasets, n_points) containing amplitude data.
    energy_transition:  str
        qubit transition for which you are performing this experiment. Examples: "ge", "ef", "fh", etc.
    round_num : int, optional
        Experiment round (or iteration) number (default is 0).
    config : dict or None, optional
        Configuration dictionary used to build the overall title.
    outerFolder : str or None, optional
        Top-level directory in which to save figures.
    system_config : object or None, optional
        If provided, indicates a live experiment; used to generate title text.
    save_figs : bool, optional
        If True, the figure is saved to disk.
    reloaded_config : dict or None, optional
        Alternative configuration if no live experiment is provided.
    fig_quality : int, optional
        DPI for saving the figure (default is 100).
    device_title_word : str, optional
        Word used as the prefix in each subplot's title (default is "Resonator").
    xlabel : str, optional
        Label for the x-axis (default is "Frequency (MHz)").
    ylabel : str, optional
        Label for the y-axis (default is "Amplitude (a.u.)").
    find_min : bool, optional
        If True, for each subplot the minimum amplitude is computed (default is True).
    plot_min_line : bool, optional
        If True (and find_min is True), a vertical line is plotted at the minimum point.
    include_min_in_title : bool, optional
        If True (and find_min is True), the computed minimum frequency is included in the subplot title.
    return_min : bool, optional
        If True, returns a list of computed minimum frequencies for each dataset; otherwise, returns None.
    fig_filename : str or None, optional
        If provided, this name (within `outerFolder`) is used to save the figure.

    Returns
    -------
    list or None
        If both `find_min` and `return_min` are True, returns a list of extracted resonance (minimum)
        frequencies for each dataset. Otherwise, returns None.
    """
    if suptitle is not None and not isinstance(suptitle, str):
        raise TypeError("'suptitle' must be a string if provided.")

    os.makedirs(outerFolder, exist_ok=True)

    if energy_transition is None or not isinstance(energy_transition, str) or not energy_transition.strip():
        raise ValueError("transition must be a non-empty string like 'ge', 'ef', or 'fh'.")

    energy_transition = energy_transition.strip().lower()

    # Determine the number of datasets from the amplitude data.
    n_datasets = np.asarray(amps).shape[0]

    # Calculate a reasonable grid size for subplots.
    n_cols = math.ceil(math.sqrt(n_datasets))
    n_rows = math.ceil(n_datasets / n_cols)

    plt.figure(figsize=(n_cols * 5, n_rows * 4))
    # Update plot font sizes.
    plt.rcParams.update({
        'font.size': 14,
        'axes.titlesize': 18,
        'axes.labelsize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 14,
    })

    min_vals = []  # to store computed minimum frequencies (if any)

    # Loop over each dataset.
    for i in range(n_datasets):
        # Use the provided center frequency for this dataset; if fcenter is scalar, use it for all.
        try:
            center = fcenter[i]
        except (TypeError, IndexError):
            center = fcenter

        # Create frequency axis for this dataset.
        freqs = np.asarray(fpts) + center
        freqs = freqs[0]


        # Select the subplot.
        plt.subplot(n_rows, n_cols, i + 1)
        plt.plot(freqs, amps[i], '-', linewidth=1.5)


        # Optionally find and mark the minimum.
        if find_min:
            idx_min = np.argmin(amps[i])
            freq_min = freqs[idx_min]
            if plot_min_line:
                plt.axvline(freq_min, linestyle='--', color='orange', linewidth=1.5)
            if include_min_in_title:
                title = f"{device_title_word} {i + 1} {freq_min:.3f} MHz"
            else:
                title = f"{device_title_word} {i + 1}"
            min_vals.append(freq_min)
        else:
            title = f"{device_title_word} {i + 1}"

        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        # Add a little extra space below the minimum amplitude.
        ylo, yhi = plt.ylim()
        plt.ylim(ylo - 0.05 * (yhi - ylo), yhi)

    # Set a suptitle based on provided configuration.
    if suptitle is None:
        if system_config is not None:
            plt.suptitle(f"MUXed {energy_transition} {device_title_word.lower()} spectroscopy {config['reps']}*{config['rounds']} avgs",
                         fontsize=24, y=0.95)
        elif reloaded_config is not None:
            plt.suptitle(
                f"MUXed {energy_transition} {device_title_word.lower()} spectroscopy {reloaded_config['reps']}*{reloaded_config['rounds']} avgs",
                fontsize=24, y=0.95)
        else:
            plt.suptitle(f"MUXed {device_title_word.lower()} spectroscopy", fontsize=24, y=0.95)
    else:
        plt.suptitle(suptitle, fontsize=24, y=0.95)

    plt.tight_layout()

    # Optionally save the figure.
    if save_figs and outerFolder is not None:
        if fig_filename is None:
            # Create a subfolder based on expt_name.
            # Create the experiment folder if needed.
            outerFolder_expt = os.path.join(outerFolder, f"res_{energy_transition}")
            os.makedirs(outerFolder_expt, exist_ok=True)
            outerFolder_expt = os.path.join(outerFolder_expt, f'Q{qubit_index}')
            os.makedirs(outerFolder_expt, exist_ok=True)

            if not os.path.exists(outerFolder_expt):
                os.makedirs(outerFolder_expt)
            now = datetime.datetime.now()
            formatted_datetime = now.strftime(DATETIME_FMT)
            # File name incorporates the round number and qubit_index.
            file_name = os.path.join(outerFolder_expt, f"R_{round_num}_Q_{qubit_index + 1}_{formatted_datetime}_res_{energy_transition}.png")
        else:
            file_name = os.path.join(outerFolder, fig_filename)
        plt.savefig(file_name, dpi=fig_quality)

    plt.close()

    if return_min and find_min:
        return min_vals
    else:
        return None

def plot_center_shift(number_of_qubits, resonance_vals, power_sweep, DAC_att, ADC_att, outerFolder, suptitle = None):
    if suptitle is not None and not isinstance(suptitle, str):
        raise TypeError("'suptitle' must be a string if provided.")
    plt.figure(figsize=(12, 8))

    # Set larger font sizes
    plt.rcParams.update({
        'font.size': 14,  # Base font size
        'axes.titlesize': 18,  # Title font size
        'axes.labelsize': 16,  # Axis label font size
        'xtick.labelsize': 14,  # X-axis tick label size
        'ytick.labelsize': 14,  # Y-axis tick label size
        'legend.fontsize': 14,  # Legend font size
    })

    for i in range(number_of_qubits):
        plt.subplot(2, 3, i + 1)
        plt.plot(power_sweep, [six_resonance_vals[i] for six_resonance_vals in resonance_vals], '-', linewidth=1.5)

        plt.xlabel("Probe Gain", fontweight='normal')
        plt.ylabel("Freq (MHz)", fontweight='normal')
        plt.title(f"Resonator {i + 1}", pad=10)

    # Add a main title to the figure
    if suptitle is None:
        plt.suptitle(f"Frequency vs Probe Gain, _DAC_Att_{DAC_att}, ADC_ATT_{ADC_att}", fontsize=24, y=0.95)
    else:
        plt.suptitle(suptitle, fontsize=24, y=0.95)

    plt.tight_layout(pad=2.0)

    outerFolder_expt = os.path.join(outerFolder, 'punch_out')
    os.makedirs(outerFolder_expt, exist_ok=True)
    now = datetime.datetime.now()
    formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")
    file_name = os.path.join(outerFolder_expt,
                             f"{formatted_datetime}_punch_out_center_shift_DAC_Att_{DAC_att}_ADC_ATT_{ADC_att}.png")
    plt.savefig(file_name, dpi=300)
    plt.close()
    return

def plot_res_sweeps(number_of_qubits, fpts, fcenter, frequency_sweeps, power_sweep, DAC_att, ADC_att, outerFolder, config,
                    TWPAConsistency = False, pump_power = None, pump_freq = None, num_points = None, suptitle = None):
    if suptitle is not None and not isinstance(suptitle, str):
        raise TypeError("'suptitle' must be a string if provided.")

    plt.figure(figsize=(12, 8))
    # Set larger font sizes
    plt.rcParams.update({
        'font.size': 14,  # Base font size
        'axes.titlesize': 18,  # Title font size
        'axes.labelsize': 16,  # Axis label font size
        'xtick.labelsize': 14,  # X-axis tick label size
        'ytick.labelsize': 14,  # Y-axis tick label size
        'legend.fontsize': 14,  # Legend font size
    })

    if not TWPAConsistency: # Meaning, we are using the function for PunchoutMeasurement instead
        for power_index in range(len(power_sweep)):
            for i in range(number_of_qubits):
                plt.subplot(2, 3, i + 1)
                plt.plot(fpts + fcenter[i], frequency_sweeps[power_index][i], '-', linewidth=1.5,
                         label=round(power_sweep[power_index], 3))

                plt.xlabel("Frequency (MHz)", fontweight='normal')
                plt.ylabel("Amplitude (a.u)", fontweight='normal')
                plt.title(f"Resonator {i + 1}", pad=10)
                plt.legend(loc='upper left', fontsize=6, title='Gain')

        # Add a main title to the figure
        if suptitle is None:
            plt.suptitle(f"Resonance At Various Probe Gains DAC_Att_{DAC_att}, ADC_ATT_{ADC_att}", fontsize=24, y=0.95)
        else:
            plt.suptitle(suptitle, fontsize=24, y=0.95)

        outerFolder_expt = os.path.join(outerFolder, "punch_out")
        os.makedirs(outerFolder_expt, exist_ok=True)
        now = datetime.datetime.now()
        formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")
        file_name = os.path.join(outerFolder_expt,
                                 f"{formatted_datetime}_punch_out_res_sweep_DAC_Att_{DAC_att}_ADC_ATT_{ADC_att}.png")

    elif TWPAConsistency: # here we are using the function for the TWPAConsistencyMeasurement measurement
        if pump_power is not None and pump_freq is not None and num_points is not None:
            for meas_index in range(num_points):
                for i in range(len(config['res_freq_ge'])):
                    plt.subplot(2, 2, i + 1)
                    plt.plot(fpts.T[i], frequency_sweeps[meas_index][i], '-', linewidth=1.5,
                             label=(meas_index+1))

                    plt.xlabel("Frequency (MHz)", fontweight='normal')
                    plt.ylabel("Amplitude (a.u)", fontweight='normal')
                    plt.title(f"Resonator {i + 1}", pad=10)
                    plt.legend(loc='upper left', fontsize=6, title='Meas Num')

            # Add a main title to the figure
            if suptitle is None:
                plt.suptitle(f"Resonance With TWPA: {pump_freq/1e9} GHz, {pump_power} dBm", fontsize=24, y=0.95)
            else:
                plt.suptitle(suptitle, fontsize=24, y=0.95)


            outerFolder_expt = os.path.join(outerFolder, 'TWPA_opt')
            os.makedirs(outerFolder_expt, exist_ok=True)
            now = datetime.datetime.now()
            formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")
            file_name = os.path.join(outerFolder_expt, f"{formatted_datetime}_TWPAcons_res_sweep.png")

        else:
            raise ValueError("You must provide values for pump_power, pump_freq, and num_points if you want to use this plotting function for TWPAConsistencyMeasurement!")
    plt.tight_layout(pad=2.0)
    plt.savefig(file_name, dpi=300)
    plt.close()
    return

def plot_TWPA_gains(pump_power, pump_freq, num_points, gains, config, outerFolder, suptitle = None):
    if suptitle is not None and not isinstance(suptitle, str):
        raise TypeError("'suptitle' must be a string if provided.")

    plt.figure(figsize=(12, 8))
    # Set larger font sizes
    plt.rcParams.update({
        'font.size': 14,  # Base font size
        'axes.titlesize': 18,  # Title font size
        'axes.labelsize': 16,  # Axis label font size
        'xtick.labelsize': 14,  # X-axis tick label size
        'ytick.labelsize': 14,  # Y-axis tick label size
        'legend.fontsize': 14,  # Legend font size
    })
    for i in range(len(config['res_freq_ge'])):
        plt.subplot(2, 2, i + 1)
        plt.scatter(range(1, num_points+1), gains[i])

        plt.xlabel("Measurement Number", fontweight='normal')
        plt.ylabel("Peak height (a.u)", fontweight='normal')
        plt.title(f"Resonator {i + 1}", pad=10)

    # Add a main title to the figure
    if suptitle is None:
        plt.suptitle(f"Amplitude Heights With TWPA: {pump_freq/1e9} GHz, {pump_power} dBm", fontsize=24, y=0.95)
    else:
        plt.suptitle(suptitle, fontsize=24, y=0.95)

    plt.tight_layout(pad=2.0)
    outerFolder_expt = os.path.join(outerFolder, 'TWPA_opt')
    os.makedirs(outerFolder_expt, exist_ok=True)
    now = datetime.datetime.now()
    formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")
    file_name = os.path.join(outerFolder_expt, f"{formatted_datetime}_TWPAcons_heights.png")
    plt.savefig(file_name, dpi=300)
    plt.close()
    print(f"For TWPA at {pump_freq/1e9} GHz, {pump_power} dBm:")
    for q in range(len(config['res_freq_ge'])):
        max_gain = np.max(gains[q])
        min_gain = np.min(gains[q])
        print(f"Q{q + 1} Max Height {max_gain}")
        print(f"Q{q + 1} Min Height {min_gain}")
    return