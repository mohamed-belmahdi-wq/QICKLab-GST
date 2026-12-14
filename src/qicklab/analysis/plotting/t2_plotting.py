"""
t2_plotting.py

This generates decaying Ramsey and Echo envelopes. It makes diagnosing dephasing limits visual.

Dependencies:
    - datetime, matplotlib, os

Usage:
    Import the module and use the functions such as plot_t2_results_individually as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import os
import datetime
import matplotlib.pyplot as plt

def plot_t2_results_individually(I, Q, delay_times, t2_est, t2_err, round_num, plot_sig, config = None, fig_quality = 100,
                                  qubit_index=None,  fit = None, outer_folder=None, expt_name="t2_ge", plot_fit=True, save_fig =True, title = None):

    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    plt.rcParams.update({'font.size': 18})

    # Calculate the middle of the plot area
    plot_middle = (ax1.get_position().x0 + ax1.get_position().x1) / 2
    if fit is not None:
        if 'I' in plot_sig:
            ax1.plot(delay_times, fit, '-', color='red', linewidth=3, label="Fit")
        if 'Q' in plot_sig:
            ax2.plot(delay_times, fit, '-', color='red', linewidth=3, label="Fit")

        # Add title, centered on the plot area
        if title is None:
            if config is not None:
                fig.text(plot_middle, 0.98,
                         f"T2R Q{qubit_index + 1}: {t2_est:.2f}us" + f", {float(config['reps'])}*{float(config['rounds'])} avgs,",
                         fontsize=24, ha='center', va='top')
            else:
                fig.text(plot_middle, 0.98,
                         f"T2R Q{qubit_index + 1}: {t2_est:.2f}us",
                         fontsize=24, ha='center', va='top')
        else:
            fig.text(plot_middle, 0.98,title, fontsize=24, ha='center', va='top')

    else:
        # Add title, centered on the plot area
        if title is None:
            if config is not None:
                fig.text(plot_middle, 0.98,
                         f"T2 Measurement Q{qubit_index + 1}" + f", {float(config['reps'])}*{float(config['rounds'])} avgs," ,
                         fontsize=24, ha='center', va='top')
            else:
                fig.text(plot_middle, 0.98, f"T2 Measurement Q{qubit_index + 1}", fontsize=24, ha='center', va='top')
        else:
            fig.text(plot_middle, 0.98, title, fontsize=24, ha='center', va='top')

    # I subplot
    ax1.plot(delay_times, I, label="Gain (a.u.)", linewidth=2)
    ax1.set_ylabel("I Amplitude (a.u.)", fontsize=20)
    ax1.tick_params(axis='both', which='major', labelsize=16)
    # ax1.axvline(freq_q, color='orange', linestyle='--', linewidth=2)

    # Q subplot
    ax2.plot(delay_times, Q, label="Q", linewidth=2)
    ax2.set_xlabel("Delay time (us)", fontsize=20)
    ax2.set_ylabel("Q Amplitude (a.u.)", fontsize=20)
    ax2.tick_params(axis='both', which='major', labelsize=16)
    # ax2.axvline(freq_q, color='orange', linestyle='--', linewidth=2)

    if plot_fit:
        # I subplot
        if plot_sig=='I':
            ax1.plot(delay_times, fit, label="fit ", linewidth=2)
            ax1.set_ylabel("I Amplitude (a.u.)", fontsize=20)
            ax1.tick_params(axis='both', which='major', labelsize=16)
            # ax1.axvline(freq_q, color='orange', linestyle='--', linewidth=2)

        # Q subplot
        if plot_sig == 'Q':
            ax2.plot(delay_times, fit, label="fit", linewidth=2)
            ax2.set_xlabel("Delay time (us)", fontsize=20)
            ax2.set_ylabel("Q Amplitude (a.u.)", fontsize=20)
            ax2.tick_params(axis='both', which='major', labelsize=16)

    # Adjust spacing
    plt.tight_layout()

    # Adjust the top margin to make room for the title
    plt.subplots_adjust(top=0.93)

    if save_fig:
        outerFolder_expt = os.path.join(outer_folder, expt_name)
        os.makedirs(outerFolder_expt, exist_ok=True)
        now = datetime.datetime.now()
        formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")
        file_name = os.path.join(outerFolder_expt, f"R_{round_num}_" + f"Q{qubit_index + 1}_" + f"{formatted_datetime}_" + expt_name + f"_q{qubit_index + 1}.png")
        fig.savefig(file_name, dpi=fig_quality, bbox_inches='tight')
        plt.close(fig)