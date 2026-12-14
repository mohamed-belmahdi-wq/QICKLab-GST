"""
metric_vs_time_plots.py

This plots things like T1 or Transition frequency shifting over several hours. It tracks environmental drifts in the fridge.

Dependencies:
    - math, matplotlib, numpy, os, utils

Usage:
    Import the module and use the functions such as scatter_plot_vs_time_with_fit_errs, plot_with_errs_single_plot as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import os
import math

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.ticker import StrMethodFormatter

from ...utils.data_utils import remove_none_values

def scatter_plot_vs_time_with_fit_errs(date_times, y_data, number_of_qubits, y_data_name='', save_name='', save_folder_path='', y_label='', show_legends=False, fit_err=None, final_figure_quality=100, title = None):
    """
    Create scatter plots versus time for multiple qubits, including error bars.

    This function plots data for each qubit on separate subplots arranged dynamically based on
    the number of qubits that have non-empty data. The function sorts the data based on time,
    adds error bars, and optionally saves the figure.

    Parameters
    ----------
    date_times : list of lists
        Each element is a list of date/time values for a qubit.
    y_data : list of lists
        Each element is a list of numerical data values for a qubit.
    fit_err : list of lists
        Each element is a list of error values corresponding to the y_data for a qubit.
    number_of_qubits : int
        Total number of qubits provided (some may have no data).
    y_data_name : str, optional
        Name of the data (used in the overall title).
    save_name : str, optional
        Base name for the saved figure file.
    save_folder_path : str, optional
        Folder path where the figure will be saved.
    y_label : str, optional
        Label for the y-axis.
    show_legends : bool, optional
        If True, displays legends on the subplots.
    final_figure_quality : int, optional
        DPI for saving the figure (default is 100).

    Returns
    -------
    None
    """
    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    os.makedirs(save_folder_path, exist_ok=True)

    font = 14
    colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink']

    # Determine which qubits actually have data.
    valid_indices = []
    for i in range(number_of_qubits):
        if len(date_times[i]) > 0 and len(y_data[i]) > 0:
            valid_indices.append(i)

    effective_qubits = len(valid_indices)
    if effective_qubits == 0:
        print("No data available to plot.")
        return

    # Dynamically set grid dimensions; for example, up to 3 columns.
    n_cols = min(3, effective_qubits)
    n_rows = math.ceil(effective_qubits / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))

    # Ensure axes is a flat list.
    if effective_qubits == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    plt.suptitle(f'{y_data_name} vs Time', fontsize=font)

    # Loop over each valid qubit's data.
    for j, i in enumerate(valid_indices):
        ax = axes[j]

        if title is None:
            ax.set_title(f"Qubit {i + 1}", fontsize=font)
        else:
            ax.set_title(title, fontsize=font)

        x = date_times[i]  # List of date/time values.
        y = y_data[i]
        if fit_err is not None:
            err = fit_err[i]

        # Combine data and sort by time.
        if fit_err is not None:
            combined = list(zip(x, y, err))
        else:
            combined = list(zip(x, y))
        combined.sort(key=lambda tup: tup[0])

        # If after sorting there is no data, hide the subplot.
        if len(combined) == 0:
            ax.set_visible(False)
            continue

        # Unpack the sorted data and remove any None values.
        if fit_err is not None:
            sorted_x, sorted_y, sorted_err = zip(*combined)
            sorted_x = np.array(sorted_x)
            sorted_y, sorted_x, sorted_err = remove_none_values(sorted_y, list(sorted_x), sorted_err)
        else:
            sorted_x, sorted_y = zip(*combined)
            sorted_x = np.array(sorted_x)
            sorted_y, sorted_x = remove_none_values(sorted_y, list(sorted_x))

        # Plot error bars if provided.
        if fit_err is not None:
            ax.errorbar(
                sorted_x, sorted_y, yerr=sorted_err,
                fmt='none',
                ecolor=colors[i % len(colors)],
                elinewidth=1,
                capsize=0
            )

        # Plot the scatter data.
        ax.scatter(
            sorted_x, sorted_y,
            s=10,
            color=colors[i % len(colors)],
            alpha=0.5
        )

        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax.tick_params(axis='x', rotation=45)
        ax.ticklabel_format(style="plain", axis="y")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))

        if show_legends:
            ax.legend(edgecolor='black')
        ax.set_xlabel('Time (Days)', fontsize=font - 2)
        ax.set_ylabel(y_label, fontsize=font - 2)
        ax.tick_params(axis='both', which='major', labelsize=8)

    # Hide any remaining unused subplots in the grid.
    for j in range(len(valid_indices), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(save_folder_path, f'{save_name}_vs_time.png'),
                transparent=False, dpi=final_figure_quality)
    plt.close()

def plot_with_errs_single_plot(date_times, y_data, fit_err=None, y_data_name='', save_name='', save_folder_path='', y_label='', final_figure_quality=100, title=None):
    """
    Create a scatter plot versus time for a single qubit, including optional error bars.

    Parameters
    ----------
    date_times : list
        List of datetime values.
    y_data : list
        List of numerical data values.
    fit_err : list, optional
        List of error values corresponding to y_data.
    y_data_name : str, optional
        Name of the data (used in the overall title).
    save_name : str, optional
        Base name for the saved figure file.
    save_folder_path : str, optional
        Folder path where the figure will be saved.
    y_label : str, optional
        Label for the y-axis.
    final_figure_quality : int, optional
        DPI for saving the figure (default is 100).
    title : str, optional
        Title for the subplot. Defaults to None.

    Returns
    -------
    None
    """
    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    os.makedirs(save_folder_path, exist_ok=True)

    font = 14
    color = 'blue'

    # Combine and sort by time
    if fit_err is not None:
        combined = list(zip(date_times, y_data, fit_err))
    else:
        combined = list(zip(date_times, y_data))
    combined.sort(key=lambda tup: tup[0])

    if len(combined) == 0:
        print("No data available to plot.")
        return

    # Unpack and drop None values
    if fit_err is not None:
        sorted_x, sorted_y, sorted_err = zip(*combined)
        sorted_x = np.array(sorted_x)
        sorted_y, sorted_x, sorted_err = remove_none_values(sorted_y, list(sorted_x), sorted_err)
    else:
        sorted_x, sorted_y = zip(*combined)
        sorted_x = np.array(sorted_x)
        sorted_y, sorted_x = remove_none_values(sorted_y, list(sorted_x))

    fig, ax = plt.subplots(figsize=(6, 4))
    plt.suptitle(f'{y_data_name} vs Time', fontsize=font)

    if title is None:
        ax.set_title("Single Qubit", fontsize=font)
    else:
        ax.set_title(title, fontsize=font)

    # Error bars if present
    if fit_err is not None:
        ax.errorbar(
            sorted_x, sorted_y, yerr=sorted_err,
            fmt='none', ecolor=color, elinewidth=1, capsize=0
        )

    # Scatter plot
    ax.scatter(
        sorted_x, sorted_y,
        s=10, color=color, alpha=0.5
    )

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.tick_params(axis='x', rotation=45)
    ax.ticklabel_format(style="plain", axis="y")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))

    ax.set_xlabel('Time (Days)', fontsize=font - 2)
    ax.set_ylabel(y_label, fontsize=font - 2)
    ax.tick_params(axis='both', which='major', labelsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(save_folder_path, f'{save_name}_vs_time.png'),
                transparent=False, dpi=final_figure_quality)
    plt.close()