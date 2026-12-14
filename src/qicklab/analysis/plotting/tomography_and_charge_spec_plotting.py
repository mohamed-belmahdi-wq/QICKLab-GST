"""
tomography_and_charge_spec_plotting.py

This draws state matrices so you can visualize quantum state vectors. It serves as visual proof for density matrix setups.

Dependencies:
    - datetime, matplotlib, os

Usage:
    Import the module and use the functions such as plot_tomography, plot_sweeps, plot2d as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import datetime
import matplotlib.pyplot as plt
import os

def plot_tomography(QubitIndex, outerFolder, vsweep, I_arr, Q_arr):
    plt.rcParams.update({
        'font.size': 14,  # Base font size
        'axes.titlesize': 18,  # Title font size
        'axes.labelsize': 16,  # Axis label font size
        'xtick.labelsize': 14,  # X-axis tick label size
        'ytick.labelsize': 14,  # Y-axis tick label size
        'legend.fontsize': 14,  # Legend font size
    })

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex='all')
    ax1.set_ylable("I Amplitude (a.u.)", fontsize=20)
    ax1.tick_params(axis='both', which='major', labelsize=16)
    ax1.plot(vsweep, I_arr, linewidth=2)  # I_arr might be the wrong shape!

    ax2.set_ylabel("Q Amplitude (a.u.)", fontsize=20)
    ax2.set_xlabel("Applied Voltage Bias (mV)", fontsize=20)
    ax2.plot(vsweep, Q_arr, linewidth=2)  # Q_arr might be the wrong shape!

    fig.suptitle(f"Charge Tomography Q{QubitIndex + 1}", fontsize=24)
    plt.tight_layout()

    plt.subplots_adjust(top=0.93)

    outerFolder_expt = os.path.join(outerFolder, 'tomography')
    os.makedirs(outerFolder_expt, exist_ok=True)
    now = datetime.datetime.now()
    formatted_datetime = now.strftime("%Y-%m-%d_%H-$M-%S")
    file_name = os.path.join(outerFolder_expt, f"{formatted_datetime}_Tomography_Q{QubitIndex + 1}.png")
    fig.savefig(file_name, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return

def plot_sweeps(QubitIndex, outerFolder, vsweep, I_arr, Q_arr, freq_arr):
    #plt.figure(figsize=(12, 8))

    # Set larger font sizes
    plt.rcParams.update({
        'font.size': 14,  # Base font size
        'axes.titlesize': 18,  # Title font size
        'axes.labelsize': 16,  # Axis label font size
        'xtick.labelsize': 14,  # X-axis tick label size
        'ytick.labelsize': 14,  # Y-axis tick label size
        'legend.fontsize': 14,  # Legend font size
    })

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex='all')
    #plt.rcParams.update({'font.size': 18})
    ax1.set_ylabel("I Amplitude (a.u.)", fontsize=20)
    ax1.tick_params(axis='both', which='major', labelsize=16)
    ax2.set_ylabel("Q Amplitude (a.u.)", fontsize=20)
    ax2.tick_params(axis='both', which='major', labelsize=16)
    ax2.set_xlabel("Qubit Frequency (MHz)", fontsize=20)

    for volt_index in range(len(vsweep)):
        ax1.plot(freq_arr[volt_index], I_arr[volt_index], linewidth=2, label=round(vsweep[volt_index],3))
        ax2.plot(freq_arr[volt_index], Q_arr[volt_index], line_width=2, label = round(vsweep[volt_index],3))

    ax1.legend(fontsize='6', title='Voltage')
    ax2.legend(fontsize='6', title='Voltage')
    fig.suptitle(f"Qubit Spectroscopy Q{QubitIndex+1} at Voltage Bias Points", fontsize=24)

    plt.tight_layout()

    # Adjust the top margin to make room for the title
    plt.subplots_adjust(top=0.93)

    outerFolder_expt = os.path.join(outerFolder, 'bias_spec')
    os.makedirs(outerFolder_expt, exist_ok=True)
    now = datetime.datetime.now()
    formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")
    file_name = os.path.join(outerFolder_expt, f"{formatted_datetime}_BiasSpec_Q{QubitIndex+1}_sweeps.png")
    fig.savefig(file_name, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return

def plot2d(QubitIndex, outerFolder, vsweep, I_arr, Q_arr, amps_arr, freq_arr):
    plt.imshow(amps_arr, aspect='auto', origin='lower',
               extent=[freq_arr[0], freq_arr[-1], vsweep[0], vsweep[-1]])
    plt.colorbar(label="Amplitude (a.u.)")
    plt.xlabel("Qubit Frequency (MHz)")
    plt.ylabel("Voltage Bias (V)")
    plt.title(f"Bias Spectrocopy for Q{QubitIndex+1}")

    # Save the plot
    outerFolder_expt = os.path.join(outerFolder, 'bias_spec')
    os.makedirs(outerFolder_expt, exist_ok=True)
    now = datetime.datetime.now()
    formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")
    file_name = os.path.join(outerFolder_expt, f"{formatted_datetime}_BiasSpec_Q{QubitIndex+1}_2d.png")
    plt.savefig(file_name, dpi=300, bbox_inches='tight')
    plt.close()
    return