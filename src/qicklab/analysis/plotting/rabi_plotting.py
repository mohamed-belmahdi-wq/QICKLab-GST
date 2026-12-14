"""
rabi_plotting.py

This draws classic Rabi oscillation sine waves. It verifies that pi-pulses are driven correctly.

Dependencies:
    - datetime, matplotlib, os

Usage:
    Import the module and use the functions such as plot_rabi as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import os
import datetime
import matplotlib.pyplot as plt


def plot_rabi(qubit_index, I, Q, gains, outerFolder, config, expt_name, title_start='', round_num=0, fig_quality = 100, plot_fit=False , plot_amplitude = False, plot_amplitude_fit = False, I_cosine_fit = None,
              Q_cosine_fit = None, amplitude_IQdata = None, amplitude_fit = None, pi_amp = None, Amplitude_Value = None, save_figs=True, optional_fname_ext = None, title = None):

    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    # Pick rows & height based on the flag
    nrows = 3 if plot_amplitude else 2
    height = 12 if plot_amplitude else 8

    if plot_fit:
        if qubit_index is None:
            raise ValueError("When plot_fit = True, qubit_index must be provided.")
        if pi_amp is None:
            raise ValueError("When plot_fit = True, pi_amp must be provided.")
        if Q_cosine_fit is None or I_cosine_fit is None:
            raise ValueError("When plot_fit = True, Q_cosine_fit and I_cosine_fit must be provided.")
    else:
        pi_amp = I_cosine_fit = Q_cosine_fit = None

    if plot_amplitude:
        if amplitude_IQdata is None:
            raise ValueError("When plot_amplitude = True, amplitude_IQdata must be provided.")
        if plot_amplitude_fit:
            if qubit_index is None:
                raise ValueError("When plot_amplitude_fit = True, qubit_index must be provided.")
            if (amplitude_fit is None) or (Amplitude_Value is None):
                raise ValueError("When amplitude_fit = True, amplitude_fit and Amplitude_Value must be provided.")
        else:
            amplitude_fit = Amplitude_Value = None

    fig, axes = plt.subplots(nrows, 1, figsize=(10, height), sharex=True)
    plt.rcParams.update({'font.size': 18})

    # Unpack axes; set ax3=None when not used
    if plot_amplitude:
        ax1, ax2, ax3 = axes
    else:
        ax1, ax2 = axes
        ax3 = None

    plt.rcParams.update({'font.size': 18})

    ax1.plot(gains, I, label="Gain (a.u.)", linewidth=2)
    ax1.set_ylabel("I Amplitude (a.u.)", fontsize=20)
    ax1.tick_params(axis='both', which='major', labelsize=16)

    ax2.plot(gains, Q, label="Q", linewidth=2)
    ax2.set_xlabel("Gain (a.u.)", fontsize=20)
    ax2.set_ylabel("Q Amplitude (a.u.)", fontsize=20)
    ax2.tick_params(axis='both', which='major', labelsize=16)

    if plot_fit:
        # Plot the fitted curves and mark the center frequency
        ax1.plot(gains, I_cosine_fit, 'r--', label='Cosine Fit')
        ax1.axvline(pi_amp, color='orange', linestyle='--', linewidth=2)
        ax2.plot(gains, Q_cosine_fit, 'r--', label='Cosine Fit')
        ax2.axvline(pi_amp, color='orange', linestyle='--', linewidth=2)

    # --- Plot amplitude data and its cosine fit on the third subplot ---
    if plot_amplitude:
        ax3.plot(gains, amplitude_IQdata, '-', label="Amplitude IQ Data", linewidth=2)
        ax3.set_xlabel("Gain (a.u.)", fontsize=20)
        ax3.set_ylabel("Amplitude (a.u.)", fontsize=20)
        ax3.tick_params(axis='both', which='major', labelsize=16)
        ax3.legend(loc='best')
        if plot_amplitude_fit:
            ax3.plot(gains, amplitude_fit, '-', color='green', linewidth=2, label="Amplitude Fit")

    plot_middle = (ax1.get_position().x0 + ax1.get_position().x1) / 2

    if title is None:
        if plot_fit:
            if config is not None:
                rabi_details = f"Rabi Q{qubit_index + 1}"  + f", {config['reps']}*{config['rounds']} avgs," + f' pi_amp: {pi_amp}'
                final_title = title_start + rabi_details
                fig.text(plot_middle, 0.98, final_title, fontsize=24, ha='center', va='top')
            else:
                rabi_details = f"Rabi Q{qubit_index + 1}, pi_amp: {pi_amp}"
                final_title = title_start + rabi_details
                fig.text(plot_middle, 0.98, final_title, fontsize=24, ha='center', va='top')
        else:
            final_title = title_start + f"Rabi Q{qubit_index + 1}"
            fig.text(plot_middle, 0.98, final_title , fontsize=24, ha='center', va='top')
    else:
        fig.text(plot_middle, 0.98, title, fontsize=24, ha='center', va='top')

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)

    if save_figs:
        outerFolder_expt = os.path.join(outerFolder, expt_name)
        os.makedirs(outerFolder_expt, exist_ok=True)
        now = datetime.datetime.now()
        formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")

        base = f"R{round_num}_Q{qubit_index + 1}_{formatted_datetime}_{expt_name}"
        if optional_fname_ext is not None:  # you could add your substudy name here
            if not isinstance(optional_fname_ext, str):
                raise TypeError("optional_fname_ext must be a string when provided.")
            optional_fname_ext = optional_fname_ext.strip().replace(" ", "_") # get rid of spaces in the filename extension if there are any
            base += f"_{optional_fname_ext}"

        file_name = os.path.join(outerFolder_expt, base + ".png")
        fig.savefig(file_name, dpi=fig_quality, bbox_inches='tight')

    plt.close(fig)