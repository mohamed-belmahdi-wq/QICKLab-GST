"""
histogram_plotting.py

This draws clean histograms of your data and overlays Gaussian shapes. It is used to visualize state discrimination.

Dependencies:
    - math, matplotlib, numpy, os, scipy

Usage:
    Import the module and use the functions such as plot_histogram_with_gaussian as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""


import os
import numpy as np
import matplotlib.pyplot as plt
import math
from scipy.stats import norm


def plot_histogram_with_gaussian(data_dict, date_dict, save_name='', save_folder_path='', data_type='', x_label='', y_label='', title=None, show_legends=False, final_figure_quality=300, n_cols=3, bin_count=55):
    """
    Plot a histogram for each dataset with an overlaid Gaussian fit.

    [Docstring shortened for brevity]
    """
    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    os.makedirs(save_folder_path, exist_ok=True)

    # Filter out entries with empty data
    filtered_data = {k: v for k, v in data_dict.items() if len(v) > 0}
    # Optionally filter date_dict if needed; here we assume keys are consistent.
    filtered_date = {k: date_dict[k] for k in filtered_data if k in date_dict}

    n_datasets = len(filtered_data)
    n_rows = math.ceil(n_datasets / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))

    if title is None:
        plt.suptitle(f'{data_type} Histograms', fontsize=16)
    else:
        plt.suptitle(title, fontsize=16)

    # If only one subplot exists, wrap it in a list.
    if n_datasets == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink', 'red', 'cyan', 'magenta', 'yellow']
    gaussian_fit_data = {}
    mean_values = {}
    std_values = {}

    for i, (key, data) in enumerate(filtered_data.items()):
        ax = axes[i]

        # Use the first label from filtered_date if available.
        date_label = filtered_date.get(key, [''])[0] if filtered_date.get(key) else ''

        # Fit a Gaussian if more than one data point is available.
        if len(data) > 1:
            mu, sigma = norm.fit(data)
            mean_values[f"{data_type} {key + 1}"] = mu
            std_values[f"{data_type} {key + 1}"] = sigma

            # Generate points for the Gaussian curve.
            x_vals = np.linspace(min(data), max(data), bin_count)
            pdf_vals = norm.pdf(x_vals, mu, sigma)

            # Obtain histogram data for scaling.
            hist_data, bins = np.histogram(data, bins=bin_count)
            scale_factor = np.diff(bins) * hist_data.sum()
            ax.plot(x_vals, pdf_vals * scale_factor, linestyle='--', linewidth=2,
                    color=colors[i % len(colors)])

            # Plot the histogram.
            ax.hist(data, bins=bin_count, alpha=0.7, color=colors[i % len(colors)],
                    edgecolor='black', label=date_label)

            # For smoother plotting (e.g., cumulative curves), compute more points.
            x_full = np.linspace(min(data), max(data), 2000)
            pdf_full = norm.pdf(x_full, mu, sigma)
            gaussian_fit_data[key] = (x_full, pdf_full)

            title_str = f"Qubit {key + 1}  mu: {mu:.2f} sigma: {sigma:.2f}"
        else:
            # If only one data point exists, only a basic histogram is plotted.
            ax.hist(data, bins=10, alpha=0.7, color=colors[i % len(colors)],
                    edgecolor='black', label=date_label)
            title_str = f"{data_type} {key + 1}"

        if show_legends:
            ax.legend()
        ax.set_title(title_str, fontsize=14)
        ax.set_xlabel(x_label, fontsize=14)
        ax.set_ylabel(y_label, fontsize=14)
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.tick_params(axis='x', rotation=45)

    # Hide any unused axes in the grid.
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(save_folder_path, f'{save_name}_hist.png'),
                transparent=False, dpi=final_figure_quality)
    plt.close(fig)

    return gaussian_fit_data, mean_values, std_values