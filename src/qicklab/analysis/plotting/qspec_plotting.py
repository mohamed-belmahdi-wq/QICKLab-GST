"""
qspec_plotting.py

This plots frequency sweeps and traces where qubit transitions happen.

Dependencies:
    - matplotlib, numpy, os

Usage:
    Import the module and use the functions such as plot_qspec_simple, plot_spec_results_individually as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

def plot_qspec_simple(qspec_probe_freqs, thisI, thisQ, fitcurve=None, title=None, ax=None):
    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    if ax is None: fig, ax = plt.subplots()
    else: fig = None
    ax.plot(qspec_probe_freqs, np.sqrt(np.square(thisI) + np.square(thisQ)), label='data')
    if fitcurve is not None: ax.plot(qspec_probe_freqs, fitcurve, label='lorentzian fit')
    ax.legend()
    ax.set_xlabel('qubit probe frequency [MHz]')
    ax.set_ylabel('I,Q magnitude [a.u.]')
    if title is not None: ax.set_title(title)
    return fig, ax

def plot_spec_results_individually(I, Q, freqs, energy_transition, title_start='', plot_fit=False, largest_amp_curve_mean=None, largest_amp_curve_fwhm=None, I_fit=None, Q_fit=None, qubit_index=None, config=None, outer_folder=None, expt_name=None, round_num=None, h5_filename = None,
                                   fig_quality=100, title = None):
    """
    Plots I and Q data with optional Lorentzian fitting for qubit spectroscopy. Note: Lorentzian fitting is done in qicklab.analysis.fit_tools.fit_lorentzian_IQ, not in this function.

    Parameters:
      I, Q: Arrays of measured amplitudes.
      freqs: Frequency values (list or numpy array).
      energy_transition: a string specifying the qubit transition for which you are performing this experiment. Examples: "ge", "ef", "fh", etc.
      title_start: str, optional. Additional text to pass to the figure title.
      plot_fit (bool): If True, plot Lorentzian fit and add spectroscopy info to title.
      fit_func (callable): Function to perform the Lorentzian fit. Should accept (I, Q, freqs, freq_q)
                           and return (mean_I, mean_Q, I_fit, Q_fit, largest_amp_curve_mean, largest_amp_curve_fwhm, fit_err).
                           Required if spec is True.
      qubit_index (int): Qubit index (0-indexed) to be used in the title when spec is True.
      config (dict): Optional configuration dictionary containing 'reps' and 'rounds' keys.
      save_figs (bool): If True, save the figure.
      outer_folder (str): Folder path to save the figure (required if save_figs is True).
      expt_name (str): Experiment name (required if save_figs is True).
      round_num (int): Round number (required if save_figs is True).
      fig_quality (int): DPI for saving the figure.

    Returns:
      If spec is True, returns (largest_amp_curve_mean, I_fit, Q_fit). Otherwise, returns None.
    """
    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    if energy_transition is None or not isinstance(energy_transition, str) or not energy_transition.strip():
        raise ValueError("transition must be a non-empty string like 'ge', 'ef', or 'fh'.")

    energy_transition = energy_transition.strip().lower()

    freqs = np.array(freqs)

    if plot_fit:
        if qubit_index is None:
            raise ValueError("When plot_fit=True, qubit_index must be provided.")
        if largest_amp_curve_mean is None:
            raise ValueError("When plot_fit=True, largest_amp_curve_mean must be provided.")
        if I_fit is None or Q_fit is None:
            raise ValueError("When plot_fit=True, I_fit and Q_fit must be provided.")

    else:
        I_fit = Q_fit = largest_amp_curve_mean = largest_amp_curve_fwhm = None

    # Create the subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    plt.rcParams.update({'font.size': 18})

    # Plot the I data
    ax1.plot(freqs, I, label='I', linewidth=2)
    ax1.set_ylabel("I Amplitude (a.u.)", fontsize=20)
    ax1.tick_params(axis='both', which='major', labelsize=16)
    ax1.legend()

    # Plot the Q data
    ax2.plot(freqs, Q, label='Q', linewidth=2)
    ax2.set_xlabel("Frequency (MHz)", fontsize=20)
    ax2.set_ylabel("Q Amplitude (a.u.)", fontsize=20)
    ax2.tick_params(axis='both', which='major', labelsize=16)
    ax2.legend()

    if plot_fit:
        # Plot the fitted curves and mark the center frequency
        ax1.plot(freqs, I_fit, 'r--', label='Lorentzian Fit')
        ax1.axvline(largest_amp_curve_mean, color='orange', linestyle='--', linewidth=2)
        ax2.plot(freqs, Q_fit, 'r--', label='Lorentzian Fit')
        ax2.axvline(largest_amp_curve_mean, color='orange', linestyle='--', linewidth=2)

    # Determine the final title text
    if title is None:
        if plot_fit:
            spec_details = f" Qubit Q{qubit_index + 1}, {energy_transition}-Freq: {largest_amp_curve_mean:.5f} MHz, FWHM: {round(largest_amp_curve_fwhm, 1)}"
            if config is not None:
                spec_details += f", {config[f'qubit_spec_{energy_transition}']['reps']}*{config[f'qubit_spec_{energy_transition}']['rounds']} avgs"
            final_title = title_start + spec_details
        else:
            final_title = title_start
    else:
        final_title = title

    # Center the title above the plot area
    plot_middle = (ax1.get_position().x0 + ax1.get_position().x1) / 2
    fig.text(plot_middle, 0.98, final_title, fontsize=24, ha='center', va='top')

    # Adjust layout and margins
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)

    # Save the figure
    if outer_folder is None:
        raise ValueError("outer_folder must be provided to save the figure")
    outerFolder_expt = os.path.join(outer_folder, expt_name)
    os.makedirs(outerFolder_expt, exist_ok=True)
    outerFolder_expt = os.path.join(outerFolder_expt, f'Q{qubit_index}')
    os.makedirs(outerFolder_expt, exist_ok=True)
    outerFolder_expt = os.path.join(outerFolder_expt, f'qspec_{energy_transition}')
    os.makedirs(outerFolder_expt, exist_ok=True)

    h5_filename = h5_filename.split('/')[-1].split('.')[0]
    file_name = os.path.join(outerFolder_expt,
                             f"{h5_filename}_plot.png")
    fig.savefig(file_name, dpi=fig_quality, bbox_inches='tight')

    plt.close(fig)