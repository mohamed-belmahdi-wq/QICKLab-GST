"""
cumulative_metric_plotting.py

This draws large-scale cumulative distributions to visualize variations over time.

Dependencies:
    - matplotlib, numpy, os

Usage:
    Import the module and use the functions such as plot_cumulative_distribution as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

def plot_cumulative_distribution(data_dict, gaussian_fit_data, save_name='', save_folder_path='', data_type='', x_label='', y_label='', final_figure_quality=300, title=None):
    """
    Plot cumulative distributions for each dataset by overlaying the empirical CDF and the cumulative Gaussian fit.

    For each dataset in `data_dict`, the function computes the empirical CDF and, if available,
    overlays the cumulative Gaussian fit derived from `gaussian_fit_data`.

    Parameters
    ----------
    data_dict : dict
        Dictionary with keys mapping to arrays/lists of numerical data.
    gaussian_fit_data : dict
        Gaussian fit data for each dataset as returned by plot_histogram_with_gaussian.
    save_name : str, optional
        Base name for saving the figure.
    save_folder_path : str, optional
        Folder path where the figure will be saved.
    data_type : str, optional
        String used in the plot title (e.g., "T1").
    x_label : str, optional
        Label for the x-axis.
    y_label : str, optional
        Label for the y-axis.
    final_figure_quality : int, optional
        DPI for saving the figure (default is 300).

    title : str, optional

    Returns
    -------
    None
    """
    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    os.makedirs(save_folder_path, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink', 'red', 'cyan', 'magenta', 'yellow']
    n_datasets = len(data_dict)

    for i in range(n_datasets):
        data = data_dict.get(i, [])
        if len(data) < 1:
            continue
        # Compute the empirical CDF.
        data_sorted = np.sort(data)
        n = len(data_sorted)
        empirical_cdf = np.linspace(1, n, n) / n

        # Plot the cumulative Gaussian fit if available.
        if i in gaussian_fit_data:
            x_full, pdf_full = gaussian_fit_data[i]
            cumulative_gaussian = np.cumsum(pdf_full) / np.sum(pdf_full)
            ax.plot(x_full, cumulative_gaussian, linestyle='--', color=colors[i % len(colors)],
                    label=f'Gauss Fit {data_type} {i + 1}')

        ax.scatter(data_sorted, empirical_cdf, color=colors[i % len(colors)],
                   s=5, label=f'{data_type} {i + 1}')

    ax.set_xlabel(x_label, fontsize=14)
    ax.set_ylabel(y_label, fontsize=14)
    if title is None:
        ax.set_title(f'Cumulative Distribution of {data_type}', fontsize=14)
    else:
        ax.set_title(title, fontsize=14)
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.legend(edgecolor='black', loc='best')
    plt.tight_layout()
    plt.savefig(os.path.join(save_folder_path, f'{save_name}_cumulative.png'),
                transparent=False, dpi=final_figure_quality)
    plt.close(fig)
