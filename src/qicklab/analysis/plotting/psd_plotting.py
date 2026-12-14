"""
psd_plotting.py

This generates Allan deviations and power spectral densities to characterize noise boundaries.

Dependencies:
    - allantools, analysis, math, matplotlib, numpy, os, scipy, utils

Usage:
    Import the module and use the functions such as plot_allan_deviation_largest_continuous_sample, plot_welch_spectral_density_largest_continuous_sample, plot_lomb_scargle_spectral_density as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import os
import math
import allantools

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from scipy.signal import welch, lombscargle
from scipy.optimize import curve_fit

from ...utils.ana_utils import split_into_continuous_segments, get_longest_continuous_segment, sort_date_time_data
from ...utils.time_utils import convert_datetimes_to_seconds
from ...analysis.fit_tools.fit_functions import allan_deviation_model

def plot_allan_deviation_largest_continuous_sample(date_times, vals, number_of_qubits, show_legends=False, label="", save_label="", save_folder_path='', final_figure_quality=100, plot_all_data_segments=False, stack_segments_yaxis=False, stack_segments_xaxis=False, resample=False, fit=False,
                                                   suptitle_allandev = None, suptitle_rawdata = None):
    """
    Plot the overlapping Allan deviation for each qubit, excluding large gaps in the data.
    In addition, also plot and save the segmented raw data versus time on the x-axis,
    using the same colormap and segmentation logic.

    [Docstring shortened for brevity]
    """
    if suptitle_allandev is not None and not isinstance(suptitle_allandev, str):
        raise TypeError("'suptitle_allandev' must be a string if provided.")
    if suptitle_rawdata is not None and not isinstance(suptitle_rawdata, str):
        raise TypeError("'suptitle_rawdata' must be a string if provided.")

    # Ensure the folder exists.
    os.makedirs(save_folder_path, exist_ok=True)
    font = 14

    # Filter out qubits with no data.
    valid_indices = [i for i in range(number_of_qubits)
                     if len(date_times[i]) > 0 and len(vals[i]) > 0]
    effective_n = len(valid_indices)
    if effective_n == 0:
        print("No valid data available to plot.")
        return

    # Create titles for valid qubits.
    titles = [f"Qubit {i + 1}" for i in valid_indices]

    # --- Allan Deviation Plot ---
    n_cols = min(3, effective_n)
    n_rows = math.ceil(effective_n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows),
                             sharex=False, sharey=False)
    if suptitle_allandev is None:
        if plot_all_data_segments:
            fig.suptitle(f'Overlapping Allan Deviation of {label} Fluctuations across Data Sets', fontsize=font)
        else:
            fig.suptitle(f'Overlapping Allan Deviation of {label} Fluctuations', fontsize=font)
    else:
        fig.suptitle(suptitle_allandev, fontsize=font)

    if effective_n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    # List to store segmentation info (for later raw data plotting).
    segmentation_info = []
    colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink']

    for j, i in enumerate(valid_indices):
        ax = axes[j]
        ax.set_title(titles[j], fontsize=font)
        data = vals[i]
        dt_objs = date_times[i]

        # Sort the data.
        sorted_times, sorted_vals = sort_date_time_data(dt_objs, data)
        if not sorted_times:
            ax.text(0.5, 0.5, "No data available", ha='center', va='center',
                    transform=ax.transAxes)
            segmentation_info.append(([], [], [], [], [], []))
            continue

        # Convert sorted times to seconds relative to the first measurement.
        time_sec = convert_datetimes_to_seconds(sorted_times)
        vals_array = np.array(sorted_vals, dtype=float)
        if len(time_sec) <= 1:
            ax.text(0.5, 0.5, "Not enough points", ha='center', va='center',
                    transform=ax.transAxes)
            segmentation_info.append(([], [], [], [], [], []))
            continue

        # Split data into continuous segments.
        segments_time, segments_vals = split_into_continuous_segments(time_sec, vals_array, gap_threshold_factor=10)
        segmentation_info.append((segments_time, segments_vals, sorted_times, sorted_vals, time_sec, vals_array))

        # ----- Plot Allan Deviation -----
        if not plot_all_data_segments:
            # Use only the largest continuous segment.
            time_sec_cont, vals_cont = get_longest_continuous_segment(segments_time, segments_vals)
            if len(time_sec_cont) <= 1:
                ax.text(0.5, 0.5, "Not enough continuous points", ha='center', va='center',
                        transform=ax.transAxes)
                continue
            if resample:
                dt_diffs_cont = np.diff(time_sec_cont)
                uniform_dt = np.median(dt_diffs_cont)
                new_time = np.arange(time_sec_cont[0], time_sec_cont[-1], uniform_dt)
                uniform_vals = np.interp(new_time, time_sec_cont, vals_cont)
                if len(new_time) < 2:
                    ax.text(0.5, 0.5, "Not enough resampled points", ha='center', va='center',
                            transform=ax.transAxes)
                    continue
            else:
                dt_diffs = np.diff(time_sec_cont)
                uniform_dt = np.median(dt_diffs)
                uniform_vals = vals_cont

            rate = 1.0 / uniform_dt
            min_tau = uniform_dt
            total_time = time_sec_cont[-1] - time_sec_cont[0]
            max_tau = total_time / 3
            tau_values = np.logspace(np.log10(min_tau), np.log10(max_tau), 50)
            taus_out, ad, ade, ns = allantools.oadev(uniform_vals, rate=rate, data_type='freq', taus=tau_values)
            if fit:
                initial_guess = [1e-14, 1e-14, 1e-14, 1e-14, 1e3]
                popt, pcov = curve_fit(allan_deviation_model, taus_out, ad, sigma=ade, p0=initial_guess)
                taus_fit = np.linspace(np.min(taus_out), np.max(taus_out), 200)
                ad_fit = allan_deviation_model(taus_fit, *popt)
                ax.plot(taus_fit, ad_fit, 'r-', label='Noise model fit')

            ax.set_xscale('log')
            ax.scatter(taus_out, ad, marker='o', color=colors[j % len(colors)], label=f"Qubit {i + 1}")
            ax.errorbar(taus_out, ad, yerr=ade, fmt='o', color=colors[j % len(colors)])
            ax.set_xlabel(r"$\tau$ (s)", fontsize=font - 2)
            ax.set_ylabel(rf"$\sigma_{{{label}}}(\tau)$ (us)", fontsize=font - 2)
            ax.tick_params(axis='both', which='major', labelsize=8)
        else:
            # Plot all segments separately.
            valid_segments = [(t, v) for t, v in zip(segments_time, segments_vals) if len(t) > 1]
            if not valid_segments:
                ax.text(0.5, 0.5, "Not enough continuous points", ha='center', va='center',
                        transform=ax.transAxes)
                continue

            if stack_segments_xaxis:
                ax.set_visible(False)
                gs_inner = gridspec.GridSpecFromSubplotSpec(1, len(valid_segments),
                                                            subplot_spec=ax.get_subplotspec(),
                                                            wspace=0.1)
                segment_colors = plt.cm.viridis(np.linspace(0, 1, len(valid_segments)))
                combined_taus = []
                first_sub_ax = None
                last_sub_ax = None
                for k, (seg_time, seg_vals) in enumerate(valid_segments):
                    if k == 0:
                        sub_ax = fig.add_subplot(gs_inner[0, k])
                        first_sub_ax = sub_ax
                        sub_ax.set_ylabel(rf"$\sigma_{{{label}}}(\tau)$ (us)", fontsize=font - 2)
                    else:
                        sub_ax = fig.add_subplot(gs_inner[0, k], sharey=first_sub_ax)
                        sub_ax.set_yticklabels([])
                    if resample:
                        dt_diffs = np.diff(seg_time)
                        uniform_dt = np.median(dt_diffs)
                        new_time = np.arange(seg_time[0], seg_time[-1], uniform_dt)
                        uniform_vals = np.interp(new_time, seg_time, seg_vals)
                        if len(new_time) < 2:
                            continue
                    else:
                        dt_diffs = np.diff(seg_time)
                        uniform_dt = np.median(dt_diffs)
                        uniform_vals = seg_vals

                    rate = 1.0 / uniform_dt
                    min_tau = uniform_dt
                    total_time = seg_time[-1] - seg_time[0]
                    max_tau = total_time / 3
                    tau_values = np.logspace(np.log10(min_tau), np.log10(max_tau), 50)
                    taus_out, ad, ade, ns = allantools.oadev(uniform_vals, rate=rate, data_type='freq', taus=tau_values)
                    if fit:
                        initial_guess = [1e-14, 1e-14, 1e-14, 1e-14, 1e3]
                        popt, pcov = curve_fit(allan_deviation_model, taus_out, ad, sigma=ade, p0=initial_guess)
                        taus_fit = np.linspace(np.min(taus_out), np.max(taus_out), 200)
                        ad_fit = allan_deviation_model(taus_fit, *popt)
                        sub_ax.plot(taus_fit, ad_fit, 'r-', label='Noise model fit')

                    combined_taus.extend(taus_out)
                    sub_ax.set_xscale('log')
                    sub_ax.scatter(taus_out, ad, marker='o', color=segment_colors[k])
                    sub_ax.errorbar(taus_out, ad, yerr=ade, fmt='o', color=segment_colors[k])
                    sub_ax.tick_params(axis='both', which='major', labelsize=8)
                    last_sub_ax = sub_ax
                if last_sub_ax is not None:
                    last_sub_ax.set_xlabel(r"$\tau$ (s)", fontsize=font - 2)
                    if combined_taus:
                        combined_taus = np.array(combined_taus)
                        last_sub_ax.set_xlim(max(min(combined_taus[combined_taus > 0]) * 0.8, 1e-3),
                                             max(combined_taus) * 1.5)
            elif stack_segments_yaxis:
                ax.set_visible(False)
                gs_inner = gridspec.GridSpecFromSubplotSpec(len(valid_segments), 1,
                                                            subplot_spec=ax.get_subplotspec(),
                                                            hspace=0.1)
                segment_colors = plt.cm.viridis(np.linspace(0, 1, len(valid_segments)))
                combined_taus = []
                first_sub_ax = None
                last_sub_ax = None
                for k, (seg_time, seg_vals) in enumerate(valid_segments):
                    if k == 0:
                        sub_ax = fig.add_subplot(gs_inner[k])
                        first_sub_ax = sub_ax
                        sub_ax.set_ylabel(rf"$\sigma_{{{label}}}(\tau)$ (us)", fontsize=font - 2)
                    else:
                        sub_ax = fig.add_subplot(gs_inner[k], sharex=first_sub_ax)
                        sub_ax.set_yticklabels([])
                    if resample:
                        dt_diffs = np.diff(seg_time)
                        uniform_dt = np.median(dt_diffs)
                        new_time = np.arange(seg_time[0], seg_time[-1], uniform_dt)
                        uniform_vals = np.interp(new_time, seg_time, seg_vals)
                        if len(new_time) < 2:
                            continue
                    else:
                        dt_diffs = np.diff(seg_time)
                        uniform_dt = np.median(dt_diffs)
                        uniform_vals = seg_vals

                    rate = 1.0 / uniform_dt
                    min_tau = uniform_dt
                    total_time = seg_time[-1] - seg_time[0]
                    max_tau = total_time / 3
                    tau_values = np.logspace(np.log10(min_tau), np.log10(max_tau), 50)
                    taus_out, ad, ade, ns = allantools.oadev(uniform_vals, rate=rate, data_type='freq', taus=tau_values)
                    if fit:
                        initial_guess = [1e-14, 1e-14, 1e-14, 1e-14, 1e3]
                        popt, pcov = curve_fit(allan_deviation_model, taus_out, ad, sigma=ade, p0=initial_guess)
                        taus_fit = np.linspace(np.min(taus_out), np.max(taus_out), 200)
                        ad_fit = allan_deviation_model(taus_fit, *popt)
                        sub_ax.plot(taus_fit, ad_fit, 'r-', label='Noise model fit')

                    combined_taus.extend(taus_out)
                    sub_ax.set_xscale('log')
                    sub_ax.scatter(taus_out, ad, marker='o', color=segment_colors[k])
                    sub_ax.errorbar(taus_out, ad, yerr=ade, fmt='o', color=segment_colors[k])
                    sub_ax.tick_params(axis='both', which='major', labelsize=8)
                    last_sub_ax = sub_ax
                if last_sub_ax is not None:
                    last_sub_ax.set_xlabel(r"$\tau$ (s)", fontsize=font - 2)
                    if combined_taus:
                        combined_taus = np.array(combined_taus)
                        last_sub_ax.set_xlim(max(min(combined_taus[combined_taus > 0]) * 0.8, 1e-3),
                                             max(combined_taus) * 1.5)
            else:
                segment_colors = plt.cm.viridis(np.linspace(0, 1, len(segments_time)))
                combined_taus = []
                for k, (seg_time, seg_vals) in enumerate(zip(segments_time, segments_vals)):
                    if len(seg_time) <= 4:
                        continue
                    if resample:
                        dt_diffs = np.diff(seg_time)
                        uniform_dt = np.median(dt_diffs)
                        new_time = np.arange(seg_time[0], seg_time[-1], uniform_dt)
                        uniform_vals = np.interp(new_time, seg_time, seg_vals)
                        if len(new_time) < 4:
                            continue
                    else:
                        dt_diffs = np.diff(seg_time)
                        uniform_dt = np.median(dt_diffs)
                        uniform_vals = seg_vals

                    rate = 1.0 / uniform_dt
                    min_tau = uniform_dt
                    total_time = seg_time[-1] - seg_time[0]
                    max_tau = total_time / 3
                    tau_values = np.logspace(np.log10(min_tau), np.log10(max_tau), 50)
                    taus_out, ad, ade, ns = allantools.oadev(uniform_vals, rate=rate, data_type='freq', taus=tau_values)
                    if fit:
                        initial_guess = [1e-14, 1e-14, 1e-14, 1e-14, 1e3]
                        popt, pcov = curve_fit(allan_deviation_model, taus_out, ad, sigma=ade, p0=initial_guess)
                        taus_fit = np.linspace(np.min(taus_out), np.max(taus_out), 200)
                        ad_fit = allan_deviation_model(taus_fit, *popt)
                        ax.plot(taus_fit, ad_fit, 'r-', label='Noise model fit')

                    combined_taus.extend(taus_out)
                    ax.scatter(taus_out, ad, marker='o', color=segment_colors[k], label=f"D{k + 1}")
                    ax.errorbar(taus_out, ad, yerr=ade, fmt='o', color=segment_colors[k])
                if combined_taus:
                    combined_taus = np.array(combined_taus)
                    ax.set_xlim(max(min(combined_taus[combined_taus > 0]) * 0.8, 1e-3),
                                max(combined_taus) * 1.5)
                ax.set_xlabel(r"$\tau$ (s)", fontsize=font - 2)
                ax.set_ylabel(rf"$\sigma_{{{label}}}(\tau)$ (us)", fontsize=font - 2)
                ax.tick_params(axis='both', which='major', labelsize=8)
                ax.set_xscale('log')

        if show_legends and (not plot_all_data_segments or (
                plot_all_data_segments and not (stack_segments_yaxis or stack_segments_xaxis))):
            ax.legend(loc='best', edgecolor='black')

    # Hide any unused axes.
    for j in range(effective_n, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    if plot_all_data_segments:
        if stack_segments_yaxis:
            save_label = save_label + 'all_segments_stacked'
        elif stack_segments_xaxis:
            save_label = save_label + 'all_segments_xstacked'
        else:
            save_label = save_label + 'all_segments'
    plt.savefig(os.path.join(save_folder_path, f'{save_label}_allan_deviation_continuous.png'),
                transparent=False, dpi=final_figure_quality)
    plt.close(fig)

    # --- Raw Data Segments vs. Time ---
    fig2, axes2 = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows),
                               sharex=False, sharey=False)
    if suptitle_rawdata is None:
        fig2.suptitle(f"Segmented {label} Data", fontsize=font)
    else:
        fig2.suptitle(suptitle_rawdata, fontsize=font)

    if effective_n == 1:
        axes2 = [axes2]
    else:
        axes2 = axes2.flatten()

    for j, i in enumerate(valid_indices):
        ax = axes2[j]
        ax.set_title(titles[j], fontsize=font)
        segments_time, segments_vals, sorted_times, sorted_vals, time_sec, vals_array = segmentation_info[j]

        if len(time_sec) <= 1:
            ax.text(0.5, 0.5, "No data available", ha='center', va='center',
                    transform=ax.transAxes)
            continue

        if not plot_all_data_segments:
            time_sec_cont, vals_cont = get_longest_continuous_segment(segments_time, segments_vals)
            if len(time_sec_cont) <= 1:
                ax.text(0.5, 0.5, "Not enough continuous points", ha='center', va='center',
                        transform=ax.transAxes)
                continue
            ax.plot(time_sec_cont, vals_cont, marker='o', color=colors[j % len(colors)], label=f"Qubit {i + 1}")
        else:
            valid_segments = [(t, v) for t, v in zip(segments_time, segments_vals) if len(t) > 1]
            if not valid_segments:
                ax.text(0.5, 0.5, "Not enough continuous points", ha='center', va='center',
                        transform=ax.transAxes)
                continue

            if stack_segments_xaxis:
                ax.set_visible(False)
                gs_inner = gridspec.GridSpecFromSubplotSpec(1, len(valid_segments),
                                                            subplot_spec=ax.get_subplotspec(),
                                                            wspace=0.1)
                segment_colors = plt.cm.viridis(np.linspace(0, 1, len(valid_segments)))
                for k, (seg_time, seg_vals) in enumerate(valid_segments):
                    if k == 0:
                        sub_ax = fig2.add_subplot(gs_inner[0, k])
                        sub_ax.set_ylabel(f"{label} Value", fontsize=font - 2)
                    else:
                        sub_ax = fig2.add_subplot(gs_inner[0, k], sharey=sub_ax)
                        sub_ax.set_yticklabels([])
                    sub_ax.plot(seg_time, seg_vals, marker='o', color=segment_colors[k])
                    sub_ax.tick_params(axis='both', which='major', labelsize=8)
                if sub_ax is not None:
                    sub_ax.set_xlabel("Time (s)", fontsize=font - 2)
            elif stack_segments_yaxis:
                ax.set_visible(False)
                gs_inner = gridspec.GridSpecFromSubplotSpec(len(valid_segments), 1,
                                                            subplot_spec=ax.get_subplotspec(),
                                                            hspace=0.1)
                segment_colors = plt.cm.viridis(np.linspace(0, 1, len(valid_segments)))
                for k, (seg_time, seg_vals) in enumerate(valid_segments):
                    if k == 0:
                        sub_ax = fig2.add_subplot(gs_inner[k])
                        sub_ax.set_ylabel(f"{label} Value", fontsize=font - 2)
                    else:
                        sub_ax = fig2.add_subplot(gs_inner[k], sharex=sub_ax)
                        sub_ax.set_yticklabels([])
                    sub_ax.plot(seg_time, seg_vals, marker='o', color=segment_colors[k])
                    sub_ax.tick_params(axis='both', which='major', labelsize=8)
                if sub_ax is not None:
                    sub_ax.set_xlabel("Time (s)", fontsize=font - 2)
            else:
                segment_colors = plt.cm.viridis(np.linspace(0, 1, len(segments_time)))
                for k, (seg_time, seg_vals) in enumerate(zip(segments_time, segments_vals)):
                    if len(seg_time) <= 1:
                        continue
                    ax.plot(seg_time, seg_vals, marker='o', color=segment_colors[k], label=f"D{k + 1}")
                ax.set_xlabel("Time (s)", fontsize=font - 2)
                ax.set_ylabel(f"{label} Value", fontsize=font - 2)
                ax.tick_params(axis='both', which='major', labelsize=8)
        if show_legends and (not plot_all_data_segments or (
                plot_all_data_segments and not (stack_segments_yaxis or stack_segments_xaxis))):
            ax.legend(loc='best', edgecolor='black')

    for j in range(effective_n, len(axes2)):
        axes2[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(save_folder_path, f'{save_label}_data_segments.png'),
                transparent=False, dpi=final_figure_quality)
    plt.close(fig2)


def plot_welch_spectral_density_largest_continuous_sample(date_times, vals, number_of_qubits, show_legends=False, label="", save_label="", save_folder_path='', final_figure_quality=100, plot_all_data_segments=False, stack_segments_yaxis=False, stack_segments_xaxis=False, resample=False, suptitle = None):
    """
    Plot the spectral density of fluctuations using Welch's method for each qubit,
    using only the largest continuous segment of data resampled onto a uniform grid
    when plot_all_data_segments is False. If plot_all_data_segments is True, each continuous
    data segment is processed individually and its spectral density calculated and plotted on the same axis.
    When stack_segments_yaxis is True, each segment is plotted on its own vertically stacked subplot
    (sharing the x-axis but with independent y-axes, with only one full y-label shown).
    When stack_segments_xaxis is True, the segments are arranged side-by-side (stacked along the x-axis)
    sharing a common y-axis.
    """
    if suptitle is not None and not isinstance(suptitle, str):
        raise TypeError("'suptitle' must be a string if provided.")

    os.makedirs(save_folder_path, exist_ok=True)
    font = 14

    # Filter out qubits that do not have any data.
    valid_indices = [i for i in range(number_of_qubits) if len(date_times[i]) > 0 and len(vals[i]) > 0]
    effective_n = len(valid_indices)
    if effective_n == 0:
        print("No valid data available to plot.")
        return

    # Dynamically determine subplot grid.
    n_cols = min(3, effective_n)
    n_rows = math.ceil(effective_n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows),
                             sharex=False, sharey=False)
    if suptitle is None:
        if plot_all_data_segments:
            fig.suptitle(f'Welch-method Spectral Density of {label} Fluctuations across Data Sets', fontsize=font)
        else:
            fig.suptitle(f'Welch-method Spectral Density of {label} Fluctuations', fontsize=font)
    else:
        fig.suptitle(suptitle, fontsize=font)

    if effective_n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink']
    titles = [f"Qubit {i + 1}" for i in valid_indices]

    # Process each valid qubit's data.
    for j, i in enumerate(valid_indices):
        ax = axes[j]
        ax.set_title(titles[j], fontsize=font)

        data = vals[i]
        dt_objs = date_times[i]

        sorted_times, sorted_vals = sort_date_time_data(dt_objs, data)
        if not sorted_times:
            ax.text(0.5, 0.5, "No data available", ha='center', va='center', transform=ax.transAxes)
            continue

        time_sec = convert_datetimes_to_seconds(sorted_times)
        vals_array = np.array(sorted_vals, dtype=float)
        if len(time_sec) <= 1:
            ax.text(0.5, 0.5, "Not enough points", ha='center', va='center', transform=ax.transAxes)
            continue

        segments_time, segments_vals = split_into_continuous_segments(time_sec, vals_array, gap_threshold_factor=10)

        if not plot_all_data_segments:
            time_sec_cont, vals_cont = get_longest_continuous_segment(segments_time, segments_vals)
            if len(time_sec_cont) <= 1:
                ax.text(0.5, 0.5, "Not enough continuous points", ha='center', va='center', transform=ax.transAxes)
                continue
            if resample:
                dt_diffs_cont = np.diff(time_sec_cont)
                uniform_dt = np.median(dt_diffs_cont)
                new_time = np.arange(time_sec_cont[0], time_sec_cont[-1], uniform_dt)
                uniform_vals = np.interp(new_time, time_sec_cont, vals_cont)
                if len(new_time) < 2:
                    ax.text(0.5, 0.5, "Not enough resampled points", ha='center', va='center', transform=ax.transAxes)
                    continue
                dt_uniform = new_time[1] - new_time[0]
            else:
                dt_uniform = time_sec_cont[1] - time_sec_cont[0]
                uniform_vals = vals_cont
            fs = 1.0 / dt_uniform

            freq, psd = welch(uniform_vals, fs=fs, nperseg=500, scaling='density')

            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.plot(freq, psd, marker='o', linestyle='none', color=colors[j % len(colors)], label=f"Qubit {i + 1}")
            ax.set_xlabel("Frequency (Hz)", fontsize=font - 2)
            ax.set_ylabel(rf"$S_{{{label}}}$ ($\mu s^2$/Hz)", fontsize=font - 2)
            ax.tick_params(axis='both', which='major', labelsize=8)
        else:
            valid_segments = [(t, v) for t, v in zip(segments_time, segments_vals) if len(t) > 1]
            if not valid_segments:
                ax.text(0.5, 0.5, "Not enough continuous points", ha='center', va='center', transform=ax.transAxes)
                continue

            if stack_segments_xaxis:
                ax.set_visible(False)
                gs_inner = gridspec.GridSpecFromSubplotSpec(1, len(valid_segments),
                                                            subplot_spec=ax.get_subplotspec(),
                                                            wspace=0.1)
                segment_colors = plt.cm.viridis(np.linspace(0, 1, len(valid_segments)))
                combined_freqs = []
                first_sub_ax = None
                last_sub_ax = None
                for k, (seg_time, seg_vals) in enumerate(valid_segments):
                    if k == 0:
                        sub_ax = fig.add_subplot(gs_inner[0, k])
                        first_sub_ax = sub_ax
                        sub_ax.set_ylabel(rf"$S_{{{label}}}$ ($\mu s^2$/Hz)", fontsize=font - 2)
                    else:
                        sub_ax = fig.add_subplot(gs_inner[0, k], sharey=first_sub_ax)
                        sub_ax.set_yticklabels([])
                    if resample:
                        dt_diffs = np.diff(seg_time)
                        uniform_dt = np.median(dt_diffs)
                        new_time = np.arange(seg_time[0], seg_time[-1], uniform_dt)
                        uniform_vals = np.interp(new_time, seg_time, seg_vals)
                        if len(new_time) < 2:
                            continue
                        dt_uniform = new_time[1] - new_time[0]
                    else:
                        dt_uniform = seg_time[1]-seg_time[0]
                        uniform_vals = seg_vals
                    fs = 1.0 / dt_uniform
                    freq, psd = welch(uniform_vals, fs=fs, nperseg=500, scaling='density')
                    combined_freqs.extend(freq)
                    sub_ax.set_xscale('log')
                    sub_ax.set_yscale('log')
                    sub_ax.plot(freq, psd, marker='o', linestyle='none', color=segment_colors[k])
                    sub_ax.tick_params(axis='both', which='major', labelsize=8)
                    sub_ax.ticklabel_format(useOffset=False, style='plain', axis='both')
                    last_sub_ax = sub_ax
                if last_sub_ax is not None:
                    last_sub_ax.set_xlabel("Frequency (Hz)", fontsize=font - 2)
                    if combined_freqs:
                        combined_freqs = np.array(combined_freqs)
                        last_sub_ax.set_xlim(max(min(combined_freqs[combined_freqs > 0]) * 0.8, 1e-3),
                                              max(combined_freqs) * 1.5)
            elif stack_segments_yaxis:
                ax.set_visible(False)
                gs_inner = gridspec.GridSpecFromSubplotSpec(len(valid_segments), 1,
                                                            subplot_spec=ax.get_subplotspec(),
                                                            hspace=0.1)
                segment_colors = plt.cm.viridis(np.linspace(0, 1, len(valid_segments)))
                combined_freqs = []
                first_sub_ax = None
                last_sub_ax = None
                for k, (seg_time, seg_vals) in enumerate(valid_segments):
                    if k == 0:
                        sub_ax = fig.add_subplot(gs_inner[k])
                        first_sub_ax = sub_ax
                        sub_ax.set_ylabel(rf"$S_{{{label}}}$ ($\mu s^2$/Hz)", fontsize=font - 2)
                    else:
                        sub_ax = fig.add_subplot(gs_inner[k], sharex=first_sub_ax)
                        sub_ax.set_yticklabels([])
                    if resample:
                        dt_diffs = np.diff(seg_time)
                        uniform_dt = np.median(dt_diffs)
                        new_time = np.arange(seg_time[0], seg_time[-1], uniform_dt)
                        uniform_vals = np.interp(new_time, seg_time, seg_vals)
                        if len(new_time) < 2:
                            continue
                        dt_uniform = new_time[1] - new_time[0]
                    else:
                        dt_uniform = seg_time[1]-seg_time[0]
                        uniform_vals = seg_vals
                    fs = 1.0 / dt_uniform
                    freq, psd = welch(uniform_vals, fs=fs, nperseg=500, scaling='density')
                    combined_freqs.extend(freq)
                    sub_ax.set_xscale('log')
                    sub_ax.set_yscale('log')
                    sub_ax.plot(freq, psd, marker='o', linestyle='none', color=segment_colors[k])
                    sub_ax.tick_params(axis='both', which='major', labelsize=8)
                    sub_ax.ticklabel_format(useOffset=False, style='plain', axis='both')
                    last_sub_ax = sub_ax
                if last_sub_ax is not None:
                    last_sub_ax.set_xlabel("Frequency (Hz)", fontsize=font - 2)
                    if combined_freqs:
                        combined_freqs = np.array(combined_freqs)
                        last_sub_ax.set_xlim(max(min(combined_freqs[combined_freqs > 0]) * 0.8, 1e-3),
                                              max(combined_freqs) * 1.5)
            else:
                segment_colors = plt.cm.viridis(np.linspace(0, 1, len(segments_time)))
                combined_freqs = []
                for j_seg, (seg_time, seg_vals) in enumerate(zip(segments_time, segments_vals)):
                    if len(seg_time) <= 1:
                        continue
                    if resample:
                        dt_diffs = np.diff(seg_time)
                        uniform_dt = np.median(dt_diffs)
                        new_time = np.arange(seg_time[0], seg_time[-1], uniform_dt)
                        uniform_vals = np.interp(new_time, seg_time, seg_vals)
                        if len(new_time) < 2:
                            continue
                        dt_uniform = new_time[1] - new_time[0]
                    else:
                        dt_uniform = seg_time[1]-seg_time[0]
                        uniform_vals = seg_vals
                    fs = 1.0 / dt_uniform
                    freq, psd = welch(uniform_vals, fs=fs, nperseg=500, scaling='density')
                    combined_freqs.extend(freq)
                    ax.plot(freq, psd, marker='o', linestyle='none', color=segment_colors[j_seg], label=f"D{j_seg+1}")
                if combined_freqs:
                    combined_freqs = np.array(combined_freqs)
                    ax.set_xlim(max(min(combined_freqs[combined_freqs > 0]) * 0.8, 1e-3),
                                max(combined_freqs) * 1.5)
                ax.set_xlabel("Frequency (Hz)", fontsize=font - 2)
                ax.set_ylabel(rf"$S_{{{label}}}$ ($\mu s^2$/Hz)", fontsize=font - 2)
                ax.tick_params(axis='both', which='major', labelsize=8)
                ax.set_xscale('log')
                ax.set_yscale('log')

        if show_legends and (not plot_all_data_segments or (plot_all_data_segments and not (stack_segments_yaxis or stack_segments_xaxis))):
            ax.legend(loc='best', edgecolor='black')

    # Hide any extra axes.
    for j in range(effective_n, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    if plot_all_data_segments:
        if stack_segments_yaxis:
            save_label = save_label + 'all_segments_stacked'
        elif stack_segments_xaxis:
            save_label = save_label + 'all_segments_xstacked'
        else:
            save_label = save_label + 'all_segments'
    plt.savefig(os.path.join(save_folder_path, f'{save_label}_welch_spectral_density_continuous_sample.png'),
                transparent=False, dpi=final_figure_quality)
    plt.close(fig)


def plot_lomb_scargle_spectral_density(date_times, vals, number_of_qubits, show_legends=False, label="", save_label="", save_folder_path='', final_figure_quality=100, log_freqs=False, suptitle = None):
    """
    Plot the spectral density of fluctuations using the Lomb-Scargle periodogram for each qubit.

    This function processes irregularly sampled data without resampling by directly computing
    the Lomb-Scargle periodogram. It converts the date/time strings into seconds, defines a logarithmically
    spaced frequency grid based on the total time span and median sampling interval, and then estimates the
    power spectral density (PSD). The results are plotted on a log-log scale.
    """
    if suptitle is not None and not isinstance(suptitle, str):
        raise TypeError("'suptitle' must be a string if provided.")

    os.makedirs(save_folder_path, exist_ok=True)
    font = 14

    # Filter valid qubits (those with non-empty date/time and value lists)
    valid_indices = [i for i in range(number_of_qubits) if len(date_times[i]) > 0 and len(vals[i]) > 0]
    effective_n = len(valid_indices)
    if effective_n == 0:
        print("No valid data available to plot.")
        return

    # Dynamically set up the subplot grid.
    n_cols = min(3, effective_n)
    n_rows = math.ceil(effective_n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows), sharex=False, sharey=False)
    if suptitle is None:
        fig.suptitle(f'Lomb-Scargle Spectral Density of {label} Fluctuations', fontsize=font)
    else:
        fig.suptitle(suptitle, fontsize=font)

    if effective_n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink']
    titles = [f"Qubit {i + 1}" for i in valid_indices]

    # Process each valid qubit's data.
    for j, i in enumerate(valid_indices):
        ax = axes[j]
        ax.set_title(titles[j], fontsize=font)

        data = vals[i]
        dt_objs = date_times[i]

        # Sort the data by time.
        combined = list(zip(dt_objs, data))
        combined.sort(key=lambda x: x[0])
        if combined:
            sorted_times, sorted_vals = zip(*combined)
        else:
            ax.text(0.5, 0.5, "No data available", ha='center', va='center', transform=ax.transAxes)
            continue

        # Convert sorted times to seconds relative to the first measurement.
        t0 = sorted_times[0]
        time_sec = np.array([(t - t0).total_seconds() for t in sorted_times])
        vals_array = np.array(sorted_vals, dtype=float)

        if len(time_sec) < 2:
            ax.text(0.5, 0.5, "Not enough points", ha='center', va='center', transform=ax.transAxes)
            continue

        # ---------------- Define Frequency Grid ------------------
        total_time = time_sec[-1] - time_sec[0]
        f_min = 1.0 / total_time if total_time > 0 else 1.0
        median_dt = np.median(np.diff(time_sec))
        f_max = 0.5 / median_dt if median_dt > 0 else 1.0
        n_freq = 5000
        if log_freqs:
            frequencies = np.logspace(np.log10(f_min), np.log10(f_max), n_freq)
        else:
            frequencies = np.linspace(f_min, f_max, n_freq)
        angular_frequencies = 2 * np.pi * frequencies
        # ---------------------------------------------------------

        # --------------- Compute Lomb-Scargle Periodogram ---------------
        power = lombscargle(time_sec, vals_array, angular_frequencies)
        # ----------------------------------------------------------------

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.plot(frequencies, power, marker='o', linestyle='none', color=colors[j % len(colors)],
                label=f"Qubit {i + 1}")

        if show_legends:
            ax.legend(loc='best', edgecolor='black')

        ax.set_xlabel("Frequency (Hz)", fontsize=font - 2)
        ax.set_ylabel(rf"$S_{{{label}}}$", fontsize=font - 2)
        ax.tick_params(axis='both', which='major', labelsize=8)

    # Hide any extra axes.
    for j in range(effective_n, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(save_folder_path, f'{save_label}_lomb_scargle_spectral_density.png'),
                transparent=False, dpi=final_figure_quality)
    plt.close(fig)