"""
error_vs_metric_plotting.py

This takes standard deviations and errors and graphs them. It shows the uncertainty of different datasets.

Dependencies:
    - math, matplotlib, os

Usage:
    Import the module and use the functions such as plot_error_vs_value as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import os
import math
import matplotlib.pyplot as plt

def plot_error_vs_value(data_dict, error_dict, save_name='', save_folder_path='', data_type='', x_label='', y_label='', show_legends=False, final_figure_quality=300, n_cols=3, title = None):
    """
    Create scatter plots of error versus value for each dataset.

    This function creates a grid of subplots where each subplot shows a scatter plot of values
    against their corresponding fit errors for a given dataset. Only datasets with non-empty data
    and error lists are plotted.

    Parameters
    ----------
    data_dict : dict
        Dictionary with keys mapping to arrays/lists of numerical data.
    error_dict : dict
        Dictionary with keys mapping to arrays/lists of error measurements corresponding to the data.
    save_name : str, optional
        Base name for saving the figure.
    save_folder_path : str, optional
        Folder path where the figure will be saved.
    data_type : str, optional
        String used in subplot titles (e.g., "T1").
    x_label : str, optional
        Label for the x-axis.
    y_label : str, optional
        Label for the y-axis.
    show_legends : bool, optional
        If True, display legends on the subplots.
    final_figure_quality : int, optional
        DPI for saving the figure (default is 300).
    n_cols : int, optional
        Number of columns in the subplot grid.
    title : str, optional

    Returns
    -------
    None
    """

    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    os.makedirs(save_folder_path, exist_ok=True)
    # Filter keys that exist in both dictionaries and have non-empty data
    valid_keys = [k for k in data_dict if k in error_dict and len(data_dict[k]) > 0 and len(error_dict[k]) > 0]
    n_datasets = len(valid_keys)
    if n_datasets == 0:
        print("No valid data available to plot.")
        return

    n_rows = math.ceil(n_datasets / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    if n_datasets == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink', 'red', 'cyan', 'magenta', 'yellow']
    plt.suptitle(f'{data_type} Value vs Fit Error', fontsize=16)

    for j, key in enumerate(valid_keys):
        ax = axes[j]
        data = data_dict[key]
        errors = error_dict[key]

        ax.scatter(data, errors, color=colors[j % len(colors)], label=f'{data_type} {key + 1}')
        if show_legends:
            ax.legend(edgecolor='black')
        if title is None:
            ax.set_title(f'Qubit {key + 1}', fontsize=14)
        else:
            ax.set_title(title, fontsize=14)
        ax.set_xlabel(x_label, fontsize=14)
        ax.set_ylabel(y_label, fontsize=14)
        ax.tick_params(axis='both', which='major', labelsize=14)

    # Hide any unused axes in the grid.
    for j in range(len(valid_keys), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(save_folder_path, f'{save_name}_errs_vs_{save_name}.png'),
                transparent=False, dpi=final_figure_quality)
    plt.close(fig)
