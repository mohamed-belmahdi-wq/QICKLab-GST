"""
qubit_temperatures.py

This graphs the effective physical qubit temperatures compared against the experiment time logs.

Dependencies:
    - analysis, datetime, math, matplotlib, numpy, os, scipy, typing

Usage:
    Import the module and use the functions such as do_linear_fit_and_plot_qtemps_RPM, plot_qubit_temperature_histograms_RPMs, plot_qubit_temperatures_vs_time_RPMs, qtemps_rpm_hist_helper, qtemps_rpm_pe_times_helper and others as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import matplotlib.dates as mdates
from typing import List
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib import cm, colors as mcolors
import math
from scipy.stats import norm
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
import numpy as np
import datetime
import os
from matplotlib.ticker import MaxNLocator
from ...analysis.fit_tools.qtemps_tools import ssf_fit_two_gaussians_midpoint_qtemps

def do_linear_fit_and_plot_qtemps_RPM(ax, times_arr, temps_arr, initial_time, final_time, mask, color,
                                      label_prefix):
    """
    Perform a linear regression on the subset of (times_arr, temps_arr)
    indicated by `mask` (which itself should already restrict times_arr
    to be between initial_time and final_time).  Then plot the best-fit
    line onto `ax`, extending from initial_time to final_time.

    The line is parameterized as
        temperature (mK) = m * (hours since initial_time) + b,
    and we compute an R^2 to indicate goodness of fit.  The x-axis on the
    plot is in actual datetime.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes on which to draw the fit-line.
    times_arr : 1D np.array of floats
        An array of POSIX timestamps (in seconds).  You still pass every
        timestamp in here, even those outside [initial_time, final_time].
    temps_arr : 1D np.array of floats
        The matching temperatures (mK) at each timestamp.
    initial_time : float
        POSIX timestamp (seconds) marking the "start" of the fit window.
    final_time : float
        POSIX timestamp (seconds) marking the "end" of the fit window.
    mask : 1D boolean np.array
        A boolean mask the same length as times_arr, True for any index i
        such that initial_time <= times_arr[i] <= final_time.  Only those
        points will be used for the regression.
    color : str
        Color used for drawing the line.
    label_prefix : str
        A short label (e.g. "Full ramp" or "Up to 120 mK") that will be
        prepended to the slope and R^2 in the legend.
    """
    # Restrict to exactly the points the user passed (the mask should
    # already enforce initial_time <= times_arr <= final_time)
    x_sel = times_arr[mask]
    y_sel = temps_arr[mask]
    if len(x_sel) < 2:
        # Not enough points to do a proper fit. skip drawing anything.
        return

    # Convert those timestamps into "hours since initial_time"
    x_hours = (x_sel - initial_time) / 3600.0  # hrs

    # Linear regression (y = m * x + b) on (x_hours, y_sel)
    m, b = np.polyfit(x_hours, y_sel, 1)

    # Compute R-squared for these selected points
    y_fit_at_points = m * x_hours + b
    residuals = y_sel - y_fit_at_points
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_sel - np.mean(y_sel)) ** 2)
    r2 = (1 - ss_res / ss_tot) if ss_tot > 0 else np.nan

    # Build a "fine" x-grid that spans exactly from initial_time -> final_time.
    # In units of hours since initial_time, that means from t = 0 -> t = (final_time - initial_time)/3600.
    hours_start = 0.0
    hours_end = (final_time - initial_time) / 3600.0

    x_fit_line = np.linspace(hours_start, hours_end, 100)
    y_fit_line = m * x_fit_line + b

    # Convert those "hours since initial_time" back into real datetimes, so we can plot on ax.
    dt_fit = [datetime.datetime.fromtimestamp(initial_time + (h * 3600.0)) for h in x_fit_line]

    # draw the line on ax, with high zorder so it sits on top of the scatter.
    ax.plot(
        dt_fit,
        y_fit_line,
        linestyle='-',
        linewidth=2,
        color=color,
        label=f"{label_prefix}: slope={m:.1f} mK/h, R^2={r2:.2f}",
        zorder=10)

def plot_qubit_temperature_histograms_RPMs(all_files_Qtemp_results, outerFolder_save_plots, num_qubits, rel_err_cutoff=1):
    """
    Plots histograms for the temperature (T_mK) data of each qubit.

    Parameters:
    - all_files_Qtemp_results: list of dicts returned by load_plot_save_rabis_Qtemps
    - num_qubits: total number of qubits to plot (default is 6)

    # Note: All datetime objects are naive and assumed to be in Central Time (local system time).
    """
    # Set up the subplots grid (2 rows x 3 columns for 6 qubits)
    ncols = min(num_qubits, 3)
    nrows = math.ceil(num_qubits / 3)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 8))
    axes = axes.flatten() if isinstance(axes, (list, np.ndarray)) else [axes]
    axes: List[Axes] = axes  # Explicitly tell the IDE that these are Axes objects

    # Define font size and colors (same order as in your temperature-vs-time plots)
    font = 14
    colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink']
    plt.suptitle("Qubit Temperature Histograms", fontsize=font)

    # Titles for each subplot
    titles = [f"Qubit {i + 1}" for i in range(num_qubits)]

    # From Gaussian fit
    mean_values = {}
    std_values = {}

    # From weighted average method
    w_mean_values = {}
    w_std_values = {}

    # Loop over each qubit / subplot
    for i, ax in enumerate(axes):
        # Gather all temperature data for qubit i across all files.
        temp_vals = []
        temp_errs = []
        for file_result in all_files_Qtemp_results:
            qubit_data = file_result['qubits'].get(i)
            if not qubit_data:
                continue

            T_mK = qubit_data.get('T_mK')
            T_err = qubit_data.get('T_mK_err')

            # skip if either is missing or relative error is larger than threshold
            if T_mK is None or T_err is None:
                continue
            if T_err / T_mK >= rel_err_cutoff:  # rel_err_cutoff is a decimal (0.8 = a relative error of 80% and so forth)
                continue

            temp_vals.append(T_mK)
            temp_errs.append(T_err)

        # If no data is present, hide the subplot.
        if len(temp_vals) == 0:
            plt.setp(ax, visible=False)
            continue

        # Choose a fixed number of bins (you can adjust this number)
        optimal_bin_num = 20

        # Fit a Gaussian to the temperature data
        mu, std = norm.fit(temp_vals)
        mean_values[f"Qubit {i + 1}"] = mu
        std_values[f"Qubit {i + 1}"] = std

        # Inverse-variance weighted average ---------------------------------------------
        temps = np.asarray(temp_vals)
        errs = np.asarray(temp_errs)
        weights = 1.0 / errs ** 2  # w_i = 1/sigma_i^2

        w_mean = np.sum(weights * temps) / np.sum(weights)  # inverse-variance weighted average
        w_err = np.sqrt(1.0 / np.sum(
            weights))  # 1-sigma error (uncertainty) on the mean; this tells you how precisely you've determined the weighted average itself.

        w_mean_values[f"Qubit {i + 1}"] = w_mean  # weighted mean
        w_std_values[f"Qubit {i + 1}"] = w_err  # its uncertainty
        # -------------------------------------------------------------------------------

        # Generate x values for plotting the Gaussian curve
        x_vals = np.linspace(min(temp_vals), max(temp_vals), optimal_bin_num)
        # Compute the probability density function for the fitted Gaussian
        pdf_vals = norm.pdf(x_vals, mu, std)

        # Compute histogram data to determine scaling (so the Gaussian curve overlays properly)
        hist_data, bins = np.histogram(temp_vals, bins=optimal_bin_num)
        bin_width = np.diff(bins)[0]
        scale_factor = hist_data.sum() * bin_width
        # Scale the PDF accordingly
        scaled_pdf = pdf_vals * scale_factor

        # Plot the Gaussian fit (dashed line) and the histogram
        ax.plot(x_vals, scaled_pdf, linestyle='--', linewidth=2, color=colors[i % len(colors)],
                label='Gaussian fit')
        ax.hist(temp_vals, bins=optimal_bin_num, alpha=0.7, color=colors[i % len(colors)], edgecolor='black')
        # ax.axvline(w_mean, color='k', lw=2, label=f'Weighted mu = {w_mean:.2f}+/-{w_err:.2f} mK')
        # print(f"Qubit {i + 1} | Weighted Mean: {w_mean:.2f}, Gaussian mu: {mu:.2f}")
        # print(f"Weights: {weights}")
        # print(f"Sum(weights): {np.sum(weights):.2f}, Max weight: {np.max(weights):.2f}")

        # Set subplot title and labels including the Gaussian parameters
        ax.set_title(f"{titles[i]}  $\mu$: {mu:.2f} mK,  $\sigma$: {std:.2f} mK", fontsize=font)
        ax.set_xlabel("Temperature (mK)", fontsize=font)
        ax.set_ylabel("Frequency", fontsize=font)
        ax.tick_params(axis='both', which='major', labelsize=font)

    plt.tight_layout()

    hist_dir = os.path.join(outerFolder_save_plots, "qtemps_hists")
    os.makedirs(hist_dir, exist_ok=True)

    timestp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_path = os.path.join(hist_dir, f"QubitTemps_Histograms_{timestp}.png")
    print("Histogram plot saved in:", save_path)
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_qubit_temperatures_vs_time_RPMs(all_files_Qtemp_results, outerFolder_save_plots, num_qubits, yaxis_min=10, yaxis_max=950,
                                         rel_err_cutoff=1, restrict_time_xaxis=False,
                                         plot_extra_event_lines=False, rad_events_plot_lines=True,
                                         plot_error_bars=False, fit_to_line=False, average_per_heater_step=False):
    """
    Plots qubit temperatures vs. time for each qubit in a separate subplot (max 3 columns).

    Parameters:
    - all_files_Qtemp_results: list of dicts returned by `load_plot_save_rabis_Qtemps`
    - num_qubits: total number of qubits to plot (default is 6)
    - restrict_time_xaxis : do you want to plot only a certain region of time?
    - plot_extra_event_lines: do you want to plot vertical dashed lines to mark extra events that happened (besides source instalation)?
    - plot_error_bars: do you want to plot error bars?
    - fit_to_line : do you want to perform linar fits? Right now it is set up to fit two linear fits: (1)full heater ramp up 2)and up to 120 mK)
    """

    # Define the colors you want for each qubit
    colors = ["orange", "blue", "purple", "green", "brown", "pink"]
    legend_handles = []
    ncols = min(num_qubits, 3)
    nrows = math.ceil(num_qubits / 3)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols,
                             figsize=(4 * ncols, 4 * nrows),
                             sharex=False,
                             constrained_layout=True)  # set sharex=False if you want each subplot to manage ticks independently
    axes = axes.flatten() if isinstance(axes, (list, np.ndarray)) else [axes]

    fig.suptitle("Qubit Temperatures vs. Time", fontsize=16)

    # Optional: to plot radiation source events
    events_radiation = [
        (datetime.datetime(2025, 4, 21, 12, 35), "Co-60"),
        (datetime.datetime(2025, 4, 23, 12, 53), "Cs-137"),
        (datetime.datetime(2025, 4, 28, 9, 40), "Cs-137 Closer"),
        (datetime.datetime(2025, 5, 4, 18, 20), "Cs-137 Removed"),
        (datetime.datetime(2025, 5, 5, 11, 51), "Cs-137 Hot"),
        (datetime.datetime(2025, 5, 5, 14, 40), "Cs-137 removed"),
        (datetime.datetime(2025, 5, 6, 15, 28), "Cs-137 Hot"),
        (datetime.datetime(2025, 5, 6, 16, 0), "Cs-137 removed"),
        (datetime.datetime(2025, 5, 7, 10, 36), "Cs-137 Hot"),
        (datetime.datetime(2025, 5, 7, 16, 20), "Cs-137 removed")
    ]

    # Optional: Now for other events. Only relevant if plot_extra_event_lines is set to True!!!
    events_0418 = [
        (datetime.datetime(2025, 4, 18, 11, 50), "Daniel Entry"),
        (datetime.datetime(2025, 4, 18, 13, 30), "Daniel Exit"),
        (datetime.datetime(2025, 4, 18, 14, 53), "Daniel Entry"),
        (datetime.datetime(2025, 4, 18, 15, 0), "Door Intermission"),
        (datetime.datetime(2025, 4, 18, 15, 6), "Exit/Re-entry Daniel"),
        (datetime.datetime(2025, 4, 18, 15, 12), "Ryan Entry"),
        (datetime.datetime(2025, 4, 18, 15, 40), "Door Intermission"),
        (datetime.datetime(2025, 4, 18, 16, 11), "Daniel Exit"),
        (datetime.datetime(2025, 4, 18, 16, 12), "Daniel Entry"),
        (datetime.datetime(2025, 4, 18, 16, 16), "Daniel Exit")]

    events_0423 = [
        (datetime.datetime(2025, 4, 23, 12, 50), "Dan-Joyce Entry"),
        (datetime.datetime(2025, 4, 23, 12, 54), "Dan-Joyce Exit"),
        (datetime.datetime(2025, 4, 23, 13, 40), "Grace Entry"),
        (datetime.datetime(2025, 4, 23, 13, 47), "Grace Exit"),
        (datetime.datetime(2025, 4, 23, 16, 40), "Kester-Grace Entry"),
        (datetime.datetime(2025, 4, 23, 16, 48), "Kester-Grace Exit")]

    heater_events = [
        (datetime.datetime(2025, 5, 8, 18, 50), "20mK step"),
        (datetime.datetime(2025, 5, 9, 10, 24), "40mK step"),
        (datetime.datetime(2025, 5, 10, 1, 39), "60mK step"),
        (datetime.datetime(2025, 5, 10, 18, 31), "80mK step"),
        (datetime.datetime(2025, 5, 11, 14, 46), "100mK step"),
        (datetime.datetime(2025, 5, 12, 15, 11), "120mK step"),
        (datetime.datetime(2025, 5, 13, 12, 2), "140mK step"),
        (datetime.datetime(2025, 5, 14, 12, 31), "160mK step"),
        (datetime.datetime(2025, 5, 14, 22, 50), "Heater Off")]

    # Optional: Restrict plot to specific date and time window. Will only go into effect if restrict_time_xaxis = True
    # date_to_plot = datetime.date(2025, 4, 17)
    # start_datetime = datetime.time(0, 0)  # Start of the window
    # end_datetime = datetime.time(23, 59)
    start_datetime = datetime.datetime(2025, 5, 7, 16, 20)
    end_datetime = datetime.datetime(2025, 5, 16, 23, 59)

    for q in range(num_qubits):
        times = []
        temps = []
        errs = []

        for file_result in all_files_Qtemp_results:
            qubit_data = file_result['qubits'].get(q)
            if qubit_data:
                T_err = qubit_data['T_mK_err']
                T_mK = qubit_data['T_mK']

                # Skip if relative error is >= rel_err_cutoff
                if T_err / T_mK >= rel_err_cutoff:  # rel_err_cutoff is a decimal (0.8 = a relative error of 80% and so forth)
                    continue

                # if T_err > 150:  # skip if error is too large (for example, larger than 300mK)
                #     continue
                errs.append(T_err)
                temps.append(T_mK)

                timestamp = qubit_data['date']
                times.append(datetime.datetime.fromtimestamp(timestamp))

                # if T_mK > 800:
                #     print(f"High Temperature ({T_mK:.1f} mK) in file {qubit_data['filepath']} for Q{q + 1}. A1={qubit_data['A1']}, A2={qubit_data['A2']}, Qfreq={qubit_data['qubit_freq_MHz']}.")

        ax = axes[q]

        if not times:
            ax.set_visible(False)
            continue

        # ------------To average all of the points during each heater step to facilitate fitting the data to a line----------------------------------
        if average_per_heater_step:
            binned_times, binned_temps, binned_errs = [], [], []

            # Extracting heater step times
            step_events = [(dt, label) for dt, label in heater_events if "step" in label.lower()]
            step_events.sort()
            step_times = [dt for dt, _ in step_events]

            # Adding start and end boundaries
            pre_step_time = datetime.datetime.min
            post_step_time = datetime.datetime(2025, 5, 14, 22, 50)  # Heater was turned Off

            # Creating list of bin edges: [[start to 20mK], [20mK to 40mK], ..., [160mK to heater off]]
            bin_edges = [pre_step_time] + step_times + [post_step_time, datetime.datetime.max]

            times_np = np.array(times)
            temps_np = np.array(temps)
            errs_np = np.array(errs)

            # Bin and average data
            for i in range(len(bin_edges) - 1):
                start, end = bin_edges[i], bin_edges[i + 1]
                mask = (times_np >= start) & (times_np < end)

                if np.sum(mask) < 2:
                    continue  # skip bins with too few points

                avg_time = np.mean([t.timestamp() for t in times_np[mask]])
                avg_time_dt = datetime.datetime.fromtimestamp(avg_time)
                avg_temp = np.mean(temps_np[mask])
                avg_err = np.sqrt(np.sum(errs_np[mask] ** 2)) / np.sum(
                    mask)  # propagating independent, uncorrelated, Gaussian uncertainties (standard deviations).

                binned_times.append(avg_time_dt)
                binned_temps.append(avg_temp)
                binned_errs.append(avg_err)

            times, temps, errs = binned_times, binned_temps, binned_errs
        # -----------------------------------------------------------------------------------------------------

        if restrict_time_xaxis:  # tweak format as needed for the x axis ticks
            # for a single day
            # start_time = datetime.datetime.combine(date_to_plot, start_datetime)
            # end_time = datetime.datetime.combine(date_to_plot, end_datetime)
            # #Use finer ticks with hour detail
            # ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            # ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d-%H'))

            # For multiple Days
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d-%H'))
        else:
            # Use coarse ticks with just date
            # ax.xaxis.set_major_locator(mdates.DayLocator())
            # ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d\n%H:%M'))
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d-%H'))

        # plot with or without error bars
        if plot_error_bars:
            ax.errorbar(
                times,
                temps,
                yerr=errs,
                fmt='o',
                capsize=4,
                markersize=6,
                color=colors[q % len(colors)],
                label=f"Q{q + 1}"
            )
        else:
            ax.scatter(
                times,
                temps,
                marker='o',
                color=colors[q % len(colors)],
                label=f"Q{q + 1}"
            )

        ax.set_title(f"Q{q + 1}", fontsize=14)
        ax.set_ylabel("Temp (mK)", fontsize=12)
        ax.grid(False)

        # Format the x-axis to show dates in a nice format
        ax.set_ylim(yaxis_min, yaxis_max)
        ax.set_yticks(np.linspace(yaxis_min, yaxis_max, 10))

        # start_time = datetime.datetime(2025, 4, 11, 12, 30)
        # ax.set_xlim(left=start_time)

        ax.tick_params(axis='x', labelrotation=45, labelsize=10)
        ax.tick_params(axis='y', labelsize=10)

        if rad_events_plot_lines:
            for vtime, label in events_radiation:
                if not restrict_time_xaxis or (restrict_time_xaxis and start_datetime <= vtime <= end_datetime):
                    ax.axvline(vtime, color='black', linestyle='--', linewidth=1)
                    ax.text(vtime, ax.get_ylim()[1] * 0.95, label, rotation=90, verticalalignment='top',
                            horizontalalignment='right', fontsize=10)

        # Combine (conditionally) the extra events you want to plot
        plot_0418_events = False
        plot_0423_events = False
        plot_heater_events = True

        extra_events = []
        if plot_0418_events:
            extra_events += events_0418
        if plot_0423_events:
            extra_events += events_0423
        if plot_heater_events:
            extra_events += heater_events

        if restrict_time_xaxis:
            ax.set_xlim(start_datetime, end_datetime)
            ax.set_autoscale_on(False)

        if plot_extra_event_lines:
            # Only keep events within the plot window if restrict_time_xaxis is True
            if restrict_time_xaxis:
                extra_events = [(vtime, label) for vtime, label in extra_events if
                                start_datetime <= vtime <= end_datetime]

            # Map each unique label to a unique color
            unique_labels = list(dict.fromkeys(label for _, label in extra_events))
            # cmap = cm.get_cmap('tab20', len(unique_labels)) pastels
            cmap = cm.get_cmap('Set1', len(unique_labels))  # dark colors
            label_to_color = {label: mcolors.to_hex(cmap(i)) for i, label in enumerate(unique_labels)}

            # Track which labels were already used in the legend
            used_labels = set()

            # Plot vertical lines for each event, reusing colors
            for vtime, label in extra_events:
                color = label_to_color[label]
                ax.axvline(vtime, color=color, linestyle='--', linewidth=1)
                if label not in used_labels:
                    legend_handles.append(Line2D([0], [0], color=color, linestyle='--', label=label, alpha=1.0))
                    used_labels.add(label)

        if fit_to_line:  # fit data to a line, choosing where to start and stop based on event time stamps
            # pull out all three relevant heater events
            for dt, label in heater_events:
                if label == "20mK step":
                    t20_ts = dt.timestamp()
                elif label == "60mK step":
                    t60_ts = dt.timestamp()
                elif label == "120mK step":
                    t120_ts = dt.timestamp()
                elif label == "160mK step":
                    t160_ts = dt.timestamp()
                elif label == "100mK step":
                    t100_ts = dt.timestamp()

            # turn existing lists of datetimes/temps into arrays of POSIX seconds
            times_arr = np.array([t.timestamp() for t in times])
            temps_arr = np.array(temps)

            # for Q5, start at the first time stamp plotted and go all the way to 160 mK for the "full" fit,
            # but only to 120 mK for the "up to 120 mK" fit

            drop_some_pts = False  # set this to true if you want to disregard points above/under a certain temperature.
            # This introduces biases though because you are essentially selecting the data. Use only for tests.
            if q == 4:
                start_ts = times_arr.min()  # alternatively, you could start at t20_ts
                final_full_ts = t160_ts
                final_120_ts = t120_ts

                if drop_some_pts:
                    drop_region = ((times_arr >= start_ts) & (times_arr <= t60_ts) & (temps_arr > 122.0))

                    # basic time masks
                    base_mask_full = (times_arr >= start_ts) & (times_arr <= final_full_ts)
                    base_mask_to120 = (times_arr >= start_ts) & (times_arr <= final_120_ts)
                    # now remove any points in drop_region
                    mask_full = base_mask_full & (~drop_region)
                    mask_to120 = base_mask_to120 & (~drop_region)
                else:
                    mask_full = (times_arr >= start_ts) & (times_arr <= final_full_ts)
                    mask_to120 = (times_arr >= start_ts) & (times_arr <= final_120_ts)

                color_full = "black"
                color_to120 = "green"
                prefix_full = "Full ramp"
                prefix_120 = "Up to 120 mK"

            # for Q1, start at the first time stamp plotted and again go to 160 mK for the "full" fit,
            # but only to 120 mK for the "up to 120 mK" fit
            elif q == 0:
                start_ts = times_arr.min()  # alternatively, you could start at t20_ts
                final_full_ts = t160_ts
                final_120_ts = t120_ts

                if drop_some_pts:
                    drop_region1 = ((times_arr >= start_ts) & (times_arr <= t60_ts) & (temps_arr > 122.0))
                    drop_region2 = (times_arr >= t60_ts) & (times_arr <= t100_ts) & (temps_arr > 176.0)

                    drop_region = drop_region1 | drop_region2

                    # basic time masks
                    base_mask_full = (times_arr >= start_ts) & (times_arr <= final_full_ts)
                    base_mask_to120 = (times_arr >= start_ts) & (times_arr <= final_120_ts)
                    # remove any points in drop_region
                    mask_full = base_mask_full & (~drop_region)
                    mask_to120 = base_mask_to120 & (~drop_region)
                else:
                    mask_full = (times_arr >= start_ts) & (times_arr <= final_full_ts)
                    mask_to120 = (times_arr >= start_ts) & (times_arr <= final_120_ts)

                color_full = "black"
                color_to120 = "green"
                prefix_full = "Full ramp"
                prefix_120 = "Up to 120 mK"

            else:
                # skipping other q's:
                continue

            # plot the full-ramp line (20-->160 mK or 60-->160 mK)
            do_linear_fit_and_plot_qtemps_RPM(
                ax=ax,
                times_arr=times_arr,
                temps_arr=temps_arr,
                initial_time=start_ts,
                final_time=final_full_ts,
                mask=mask_full,
                color=color_full,
                label_prefix=prefix_full
            )

            # plot the "up to 120 mK" line
            do_linear_fit_and_plot_qtemps_RPM(
                ax=ax,
                times_arr=times_arr,
                temps_arr=temps_arr,
                initial_time=start_ts,
                final_time=final_120_ts,
                mask=mask_to120,
                color=color_to120,
                label_prefix=prefix_120
            )

            ax.legend(fontsize=9, loc="upper left")

        # Add a combined legend (only once)
        if q == 0 and legend_handles:
            fig.legend(handles=legend_handles)

    # Add a shared X label
    for ax in axes:
        ax.set_xlabel("Time")

    # Save the figure
    paramvstime_dir = os.path.join(outerFolder_save_plots, "params_vs_time")
    os.makedirs(paramvstime_dir, exist_ok=True)

    timestp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_path = os.path.join(paramvstime_dir, f"QubitTemps_vs_Time_{timestp}.png")
    print("Plot saved in: ", save_path)
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def qtemps_rpm_hist_helper(
    combined_qtemp_data,
    analysis_qubits,
    tot_num_of_qubits,
    rel_err_cutoff=0.4):
    """
    Convert RPM-based qtemp results into (data_dict, date_dict) for plot_histogram_with_gaussian.

    Returns
    -------
    data_dict : dict[int, list[float]]
        {qubit_index: [T_mK, ...]}
    date_dict : dict[int, list[str]]
        {qubit_index: ["YYYY-MM-DD", ...]}  (derived from per-qubit 'date' or dataset folder name)
    """
    qubits_to_plot = analysis_qubits if analysis_qubits else list(range(tot_num_of_qubits))
    data_dict = {qi: [] for qi in qubits_to_plot}
    date_dict = {qi: [] for qi in qubits_to_plot}

    for file_result in combined_qtemp_data:
        filename = file_result.get('filename') or file_result.get('filepath')
        qubits = file_result.get('qubits', {})

        for qi, qres in qubits.items():
            if qi not in data_dict:
                continue

            T = qres.get('T_mK')
            Terr = qres.get('T_mK_err')
            if T is None or Terr is None or T == 0:
                continue
            if abs(Terr) / abs(T) > rel_err_cutoff:
                continue

            data_dict[qi].append(float(T))

            ts = qres.get('date')
            if ts is not None:
                label = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
            else:
                label = os.path.basename(str(filename)) if filename else ''
            date_dict[qi].append(label)

    return data_dict, date_dict

def qtemps_rpm_pe_times_helper(all_files_Qtemp_results, num_qubits):
    """
    Put RPM qubit-temp results into the format expected by
    scatter_plot_vs_time_with_fit_errs(...).

    Parameters
    ----------
    all_files_Qtemp_results : list[dict]
        List of file_result dicts (each with a 'qubits' mapping).
    num_qubits : int
        Number of qubits to prepare (iterates 0..num_qubits-1).

    Returns
    -------
    date_times : list[list[datetime.datetime]]
        Per-qubit list of timestamps.
    pe_data : list[list[float]]
        Per-qubit list of P_e values.
    fit_err : None
        No P_e errors available; return None so the plotter skips error bars.
    """
    date_times = [[] for _ in range(num_qubits)]
    pe_data    = [[] for _ in range(num_qubits)]

    for file_result in all_files_Qtemp_results:
        qubits_map = file_result.get('qubits', {})
        for q in range(num_qubits):
            qdat = qubits_map.get(q)
            if not qdat:
                continue
            P_e = qdat.get('P_e')
            ts  = qdat.get('date')
            if P_e is None or ts is None:
                continue
            date_times[q].append(datetime.datetime.fromtimestamp(ts))
            pe_data[q].append(float(P_e))

    return date_times, pe_data, None

def plot_qubit_temp_and_pe_vs_time_RPMs(all_files_Qtemp_results, num_qubits, outerFolder_save_plots):
    """
    Plots qubit temperature (T_mK) and P_e vs. time using scatter points for each qubit (dual y-axes).
    """
    colors = ["orange", "blue", "purple", "green", "brown", "pink"]
    font = 14

    ncols = min(num_qubits, 3)
    nrows = math.ceil(num_qubits / 3)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols,
                             figsize=(4 * ncols, 4 * nrows),
                             constrained_layout=True)

    axes = axes.flatten() if isinstance(axes, (list, np.ndarray)) else [axes]
    fig.suptitle("Qubit Temperature and $P_e$ vs. Time", fontsize=font + 2)

    for q in range(num_qubits):
        times = []
        temps = []
        pe_values = []

        for file_result in all_files_Qtemp_results:
            qubit_data = file_result['qubits'].get(q)
            if qubit_data:
                timestamp = qubit_data['date']
                times.append(datetime.datetime.fromtimestamp(timestamp))
                temps.append(qubit_data['T_mK'])
                pe_values.append(qubit_data.get('P_e', None))

        if not times:
            axes[q].set_visible(False)
            continue


        ax1 = axes[q]
        ax2 = ax1.twinx()

        ax1.set_title(f"Q{q + 1}", fontsize=font)
        ax1.set_xlabel("Time", fontsize=font)

        # Temperature (left axis)
        ax1.set_ylabel("Temp (mK)", color=colors[q % len(colors)], fontsize=font)
        ax1.scatter(times, temps, color=colors[q % len(colors)], marker='o')
        ax1.tick_params(axis='y', labelcolor=colors[q % len(colors)])
        ax1.set_ylim(80, 400)

        # Pe (right axis)
        start_time = datetime.datetime(2025, 4, 11, 12, 30)
        ax1.set_xlim(left=start_time)

        ax2.set_ylabel("$P_e$", color="black", fontsize=font)
        ax2.scatter(times, pe_values, color="black", marker='x')
        ax2.tick_params(axis='y', labelcolor="black")
        ax2.set_ylim(0, 0.6)

        # Format x-axis
        ax1.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        ax1.tick_params(axis='x', rotation=45, labelsize=10)

    paramvstime_dir = os.path.join(outerFolder_save_plots, "params_vs_time")
    os.makedirs(paramvstime_dir, exist_ok=True)

    timestp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_path = os.path.join(paramvstime_dir, f"QubitTemps_and_Pe_vs_Time_{timestp}.png")
    print("Combined plot saved in:", save_path)
    plt.savefig(save_path)
    plt.close(fig)
    # plt.show()

def plot_qubit_temp_pe_freq_vs_time_RPMs(all_files_Qtemp_results, num_qubits, outerFolder_save_plots):
    """
    Plots qubit temperature (T_mK), P_e, and qubit frequency vs. time using triple y-axes.
    """
    colors = ["orange", "blue", "purple", "green", "brown", "pink"]
    font = 14

    ncols = min(num_qubits, 3)
    nrows = math.ceil(num_qubits / 3)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols,
                             figsize=(5 * ncols, 4.5 * nrows),
                             constrained_layout=True)

    axes = axes.flatten() if isinstance(axes, (list, np.ndarray)) else [axes]
    fig.suptitle("Qubit Temp, $P_e$, and Freq vs. Time", fontsize=font + 2)

    for q in range(num_qubits):
        times, temps, pe_values, freqs = [], [], [], []
        yaxis_limit = 700

        for file_result in all_files_Qtemp_results:
            qubit_data = file_result['qubits'].get(q)
            if qubit_data:
                T_mK = qubit_data['T_mK']
                if T_mK <= yaxis_limit:
                    timestamp = qubit_data['date']
                    times.append(datetime.datetime.fromtimestamp(timestamp))
                    temps.append(T_mK)
                    pe_values.append(qubit_data['P_e'])
                    freqs.append(qubit_data.get('qubit_freq_MHz'))

                # P_e = pe_values[-1]
                # if 0.4 <= P_e <= 0.55:
                #     print(
                #         f"Q{q}  |  P_e = {P_e:.3f}  |  T_mK = {qubit_data['T_mK']:.2f}  |  Freq = {qubit_data['qubit_freq_MHz']:.3f} MHz  |  Timestamp = {datetime.datetime.fromtimestamp(qubit_data['date'])}")

        if not times:
            axes[q].set_visible(False)
            continue

        ax1 = axes[q]
        ax2 = ax1.twinx()  # Right y-axis for P_e
        ax3 = ax1.twinx()  # New outer-right axis for qubit frequency
        ax3.spines.right.set_position(("outward", 60))  # offset third axis

        # Temp (left axis)
        ax1.set_ylabel("Temp (mK)", color=colors[q % len(colors)], fontsize=font)
        ax1.scatter(times, temps, color=colors[q % len(colors)], marker='o')
        ax1.tick_params(axis='y', labelcolor=colors[q % len(colors)])
        # ax1.set_ylim(100, 400)

        # Pe (middle right axis)
        ax2.set_ylabel("$P_e$", color="black", fontsize=font)
        ax2.scatter(times, pe_values, color="black", marker='x')
        ax2.tick_params(axis='y', labelcolor="black")
        ax2.set_ylim(0, 0.6)

        # Freq (outer right axis)
        ax3.set_ylabel("Qubit Freq (MHz)", color="gray", fontsize=font)
        ax3.scatter(times, freqs, color="gray", marker='^')
        ax3.tick_params(axis='y', labelcolor="gray")
        ax3.set_ylim(min(freqs) * 0.998, max(freqs) * 1.002)  # dynamic range

        # Time axis (x)
        start_time = datetime.datetime(2025, 4, 11, 12, 30)
        ax1.set_xlim(left=start_time)
        ax1.set_xlabel("Time", fontsize=font)
        ax1.set_title(f"Q{q + 1} Temp, Qfreq & P_e vs. Time", fontsize=font)

        # Add vertical dashed lines for experiment events
        experiment_date = datetime.date(2025, 4, 11)
        event_info = [
            ("13:11", "DC Bias Sweep", "red"),
            ("14:51", "Pump Freq Sweep (early)", "blue"),
            ("15:20", "Pump Freq Sweep", "blue"),
            ("15:43", "Pump Freq Sweep", "blue"),
            ("16:19", "Pump Power Sweep", "green"),
            ("16:53", "Pump Power Sweep", "green"),
            ("17:10", "DC Bias Sweep", "red")
        ]

        plotted_labels = set()

        for time_str, label, color in event_info:
            dt = datetime.datetime.strptime(f"{experiment_date} {time_str}", "%Y-%m-%d %H:%M")
            label_to_use = label if label not in plotted_labels else None
            ax1.axvline(x=dt, color=color, linestyle='--', linewidth=1.5, label=label_to_use)
            if label_to_use:
                plotted_labels.add(label)

        # Only show legend on first subplot (optional)
        if q == 0:
            ax1.legend(loc='upper left', fontsize=10)

        ax1.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        ax1.tick_params(axis='x', rotation=45, labelsize=10)

    paramvstime_dir = os.path.join(outerFolder_save_plots, "params_vs_time")
    os.makedirs(paramvstime_dir, exist_ok=True)

    timestp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    save_path = os.path.join(paramvstime_dir, f"QubitTemps_Pe_Freq_vs_Time_{timestp}.png")
    print("Combined plot saved in:", save_path)
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_qubit_temperatures_vs_time_ssf(all_qubit_temperatures, all_qubit_timestamps, all_qubit_temperatures_errs,
                                        out_dir, rel_err_cutoff=1, plot_error_bars=False):
    """Scatter plot of qubit temperatures vs. time for each qubit, optionally with error bars."""

    colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink']

    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(15, 10))
    date_fmt = DateFormatter('%m-%d-%H')

    for q in all_qubit_temperatures.keys():
        temps = all_qubit_temperatures[q]
        times = all_qubit_timestamps[q]
        errs = all_qubit_temperatures_errs[q]

        if not temps:
            continue

        # Filter out temperature data with error > 300 mK
        filtered = [(t, T, e)
                    for t, T, e in zip(times, temps, errs)
                    if
                    T > 0 and e / T < rel_err_cutoff]  # rel_err_cutoff is the relative error, it should be a decimal (aka 0.4 = 40% relative error and so forth)
        if not filtered:
            continue

        times_filtered, temps_filtered, errs_filtered = zip(*filtered)

        ax = plt.subplot(2, 3, q + 1)
        if plot_error_bars:
            ax.errorbar(
                times_filtered,
                temps_filtered,
                yerr=errs_filtered,
                fmt='o',
                capsize=4,
                markersize=5,
                color=colors[q % len(colors)],
                ecolor=colors[q % len(colors)],
                label=f"Q{q + 1}"
            )
        else:
            ax.scatter(
                times_filtered,
                temps_filtered,
                color=colors[q % len(colors)],
                alpha=0.7,
                label=f"Q{q + 1}"
            )

        ax.set_title(f"Qubit {q + 1} Temperature vs Time")
        ax.set_xlabel("Time")
        ax.set_ylabel("Temperature (mK)")
        # ax.grid(alpha=0.3)
        ax.legend()
        ax.xaxis.set_major_formatter(date_fmt)
        plt.setp(ax.get_xticklabels(), rotation=45, fontsize=10)
        ax.set_yticks(np.linspace(50, 950, 10))
        plt.setp(ax.get_yticklabels(), fontsize=10)

    plt.tight_layout()
    fname = os.path.join(
        out_dir,
        f"AllQubits_Temps_vs_Time_{datetime.datetime.now():%Y%m%d%H%M%S}.png")
    plt.savefig(fname, dpi=300)
    plt.close()
    print("Saved all-dates scatter in: ", fname)

def plot_all_qubits_hist_ssf(all_qubit_temperatures, all_qubit_temperatures_errs, out_dir, bins=20,
                             rel_err_cutoff=1):
    colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink']

    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(15, 10))

    for q in all_qubit_temperatures.keys():
        temps = all_qubit_temperatures[q]
        errs = all_qubit_temperatures_errs[q]
        if not temps:
            continue

        # Apply relative error cutoff
        filtered = [T for T, e in zip(temps, errs) if T > 0 and e / T < rel_err_cutoff]
        if not filtered:
            continue

        # Fit Gaussian to filtered temps
        mu, std = norm.fit(filtered)

        # Prepare x-axis for Gaussian overlay
        x_vals = np.linspace(min(filtered), max(filtered), 100)
        pdf_vals = norm.pdf(x_vals, mu, std)

        # Scale to match histogram height
        hist_data, bins = np.histogram(filtered, bins=bins)
        bin_width = np.diff(bins)[0]
        scale_factor = hist_data.sum() * bin_width
        scaled_pdf = pdf_vals * scale_factor

        # Plot the Gaussian fit
        ax = plt.subplot(2, 3, q + 1)
        ax.plot(x_vals, scaled_pdf, linestyle='--', linewidth=2, color=colors[q], label='Gaussian fit')

        # Plot the histograms
        ax.hist(temps, bins=bins,
                color=colors[q], alpha=0.7, edgecolor='black')
        ax.set_title(f"Qubit {q + 1}  $\mu$: {mu:.2f} mK,  $\sigma$: {std:.2f} mK")
        ax.set_xlabel("Temperature (mK)")
        ax.set_ylabel("Count")
        ax.set_xlim(left=50, right=600)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(
        out_dir,
        f"AllQubits_Temp_Hist_{datetime.datetime.now():%Y%m%d%H%M%S}.png")
    plt.savefig(fname, dpi=300)
    plt.close()
    print("Saved all-dates histogram in: ", fname)

#-----------------
def plot_ssf_ge_thresh(pairs_info: dict, plotting_path: str, numbins: int = 64):
    """
    For every (qubit,dataset) in `pairs_info`:
    -fit a two-Gaussian GMM to ig_new + ie_new
    -use the midpoint of the component means as threshold
    -save a diagnostic plot
    -collect numerical results in a return-dict

    Parameters
    ----------
    pairs_info  : { qubit_index : [record,...] } - must contain
                  ig_new  and  ie_new  per record.
    out_root    : top-level directory where plots will be written.
    numbins     : histogram bins for the diagnostic plot.

    Returns
    -------
    thresh_results : { qubit_index : [ {dataset,threshold,means,sigmas,
                                        weights,ground_idx,excited_idx}, ... ] }
    """

    thresh_results = {q: [] for q in pairs_info}

    for qid, records in pairs_info.items():
        # one folder per qubit
        q_folder = os.path.join(plotting_path, f"Q{qid + 1}")
        os.makedirs(q_folder, exist_ok=True)

        # Make a date-stamped subfolder
        date_str = datetime.datetime.now().strftime("%Y-%m-%d")
        made_on_folder = os.path.join(q_folder, f"made_on_{date_str}")
        os.makedirs(made_on_folder, exist_ok=True)

        for rec in records:
            ig_new = rec["ig_new"]  # prepared ground state data (rotated I values)
            ie_new = rec["ie_new"]  # prepared first excited state data (rotated I values)
            ds = rec.get("dataset", "NA")

            # ---------- fit & extract numbers ----------
            thresh, means, sigmas, weights, ground_idx, excited_idx = ssf_fit_two_gaussians_midpoint_qtemps(ig_new, ie_new)

            # ---------- plot to check things fitted correctly ----------
            fig, ax = plt.subplots(figsize=(7, 4))
            all_i = np.concatenate([ig_new, ie_new])

            # histogram of *all* shots (does not show overlaps)
            # n, edges, _ = ax.hist(all_i, bins=numbins, alpha=0.35, color="grey", label="all shots")
            # counts, edges = np.histogram(all_i, bins=numbins) # just extracting edges

            # Plot g and e histograms separately (shows populations that overlap)
            edges = np.linspace(all_i.min(), all_i.max(), numbins + 1)
            ax.hist(ig_new, bins=edges, alpha=0.55, color="royalblue", label="g-state")
            ax.hist(ie_new, bins=edges, alpha=0.55, color="crimson", label="e-state")

            x_grid = np.linspace(all_i.min(), all_i.max(), 400)
            g_pdf = (weights[ground_idx] /
                     (np.sqrt(2 * np.pi) * sigmas[ground_idx]) *
                     np.exp(-0.5 * ((x_grid - means[ground_idx]) /
                                    sigmas[ground_idx]) ** 2))
            e_pdf = (weights[excited_idx] /
                     (np.sqrt(2 * np.pi) * sigmas[excited_idx]) *
                     np.exp(-0.5 * ((x_grid - means[excited_idx]) /
                                    sigmas[excited_idx]) ** 2))

            # Component-specific scaling. We scale since we want to plot y-axis in counts instead of PDFs to match original SSF plots
            counts_g, _ = np.histogram(ig_new, bins=edges)
            counts_e, _ = np.histogram(ie_new, bins=edges)

            peak_g = counts_g.max()
            peak_e = counts_e.max()

            # factor that makes the PDF peak equal the tallest bar
            scale_g = peak_g / g_pdf.max()
            scale_e = peak_e / e_pdf.max()

            ax.plot(x_grid, g_pdf * scale_g, color="blue", lw=2,
                    label="ground Gaussian")
            ax.plot(x_grid, e_pdf * scale_e, color="red", lw=2,
                    label="excited Gaussian")

            # vertical markers
            ax.axvline(means[ground_idx], color="blue", ls="--")
            ax.axvline(means[excited_idx], color="red", ls="--")
            ax.axvline(thresh, color="black", ls=":",
                       label=f"g-e threshold = {thresh:.2f}")

            ax.set_title(f"Q{qid + 1}")
            ax.set_xlabel("I'  (rotated)")
            ax.set_ylabel("Counts")
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend(frameon=False)
            fig.tight_layout()

            fname = os.path.join(made_on_folder,
                                 f"Q{qid + 1}_midpoint_fit_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}.png")
            fig.savefig(fname, dpi=200)
            plt.close(fig)

            # ---------- store numbers ----------
            thresh_results[qid].append(
                dict(dataset=ds, threshold=thresh, means=means, sigmas=sigmas, weights=weights,
                     ground_idx=int(ground_idx), excited_idx=int(excited_idx)))
    print('Plots saved in:', plotting_path)
    return thresh_results

def plot_gaussians_ssf_qtemps(q_key, qubit_folder, ig_new, ground_data, excited_data, ground_gaussian,
                          excited_gaussian, pop_threshold, temperature_mk, dataset, weights, sigmas, means):
    # -----------------PLOTS TO CHECK g-state double gaussian FITS AND THRESHOLDS---------------
    # Plotting double gaussian distributions and fitting
    xlims = [np.min(ig_new), np.max(ig_new)]
    plt.figure(figsize=(10, 6))

    # Plot histogram for `ig_new`
    steps = 3000
    # numbins = round(math.sqrt(steps))
    numbins = 64
    n, bins, _ = plt.hist(ig_new, bins=numbins, range=xlims, density=False, alpha=0.5,
                          label='Histogram of $I_g$',
                          color='gray')
    # print(numbins)
    # Use the midpoints of bins to create boolean masks
    bin_centers = (bins[:-1] + bins[1:]) / 2
    ground_region = (bin_centers <= pop_threshold)
    excited_region = (bin_centers > pop_threshold)

    # Calculate scaling factors for each region
    scaling_factor_ground = max(n[ground_region]) / max(
        (weights[ground_gaussian] / (np.sqrt(2 * np.pi) * sigmas[ground_gaussian])) * np.exp(
            -0.5 * ((bin_centers[ground_region] - means[ground_gaussian]) / sigmas[
                ground_gaussian]) ** 2))

    scaling_factor_excited = max(n[excited_region]) / max(
        (weights[excited_gaussian] / (np.sqrt(2 * np.pi) * sigmas[excited_gaussian])) * np.exp(
            -0.5 * ((bin_centers[excited_region] - means[excited_gaussian]) / sigmas[
                excited_gaussian]) ** 2))

    # Generate x values for plotting Gaussian components
    x = np.linspace(xlims[0], xlims[1], 1000)
    ground_gaussian_fit = scaling_factor_ground * (
            weights[ground_gaussian] / (np.sqrt(2 * np.pi) * sigmas[ground_gaussian])) * np.exp(
        -0.5 * ((x - means[ground_gaussian]) / sigmas[ground_gaussian]) ** 2)
    excited_gaussian_fit = scaling_factor_excited * (
            weights[excited_gaussian] / (np.sqrt(2 * np.pi) * sigmas[excited_gaussian])) * np.exp(
        -0.5 * ((x - means[excited_gaussian]) / sigmas[excited_gaussian]) ** 2)

    plt.plot(x, ground_gaussian_fit, label='Ground Gaussian Fit', color='blue', linewidth=2)
    plt.plot(x, excited_gaussian_fit, label='Excited (leakage) Gaussian Fit', color='red', linewidth=2)
    plt.axvline(pop_threshold, color='black', linestyle='--', linewidth=1,
                label=f'Threshold ({pop_threshold:.2f})')

    # Add shading for ground and excited state regions
    x_vals = np.linspace(np.min(ig_new), np.max(ig_new), 1000)

    # Add shading for ground_data points
    plt.hist(
        ground_data, bins=numbins, range=[np.min(ig_new), np.max(ig_new)], density=False,
        alpha=0.5, color="blue", label="Ground Data Region", zorder=2
    )

    # Add shading for excited_data points
    plt.hist(
        excited_data, bins=numbins, range=[np.min(ig_new), np.max(ig_new)], density=False,
        alpha=0.5, color="red", label="Excited Data Region", zorder=3
    )

    # plt.hist(
    #     iq_data, bins=numbins, range=[np.min(ig_new), np.max(ig_new)], density=False,
    #     alpha=0.2, color="green", label="All IQ Data Region", zorder=1
    # )

    plt.title(
        f"Method: Ground-state double gaussian fit ; Qubit {q_key + 1} ; Temp= {temperature_mk:2f} mK")
    plt.xlabel("$I_g$' ", fontsize=14)
    plt.ylabel('Counts', fontsize=14)
    plt.legend()
    # plt.show()

    # Save the plot to the Temperatures folder
    plot_filename = os.path.join(qubit_folder,
                                 f"Q{q_key + 1}_SSF_ground_gaussianfit_Dataset{dataset}_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}.png")
    plt.savefig(plot_filename)
    # print(f"Plot saved in: {qubit_folder}")
    plt.close()

def plot_threshold_split_geSSF(q_key: int, rec: dict, out_folder: str, ssf_steps = 3000):
    """
    Plot a simple histogram split at the SSF threshold.

    Parameters
    ----------
    q_key : int
        Zero-based qubit index (so Q1 is indexed as 0, Q5 is indexed as 4, etc).
    rec : dict
        Must contain keys:
          - "ig_new" (np.ndarray): rotated SSF I values
          - "pop_threshold" (float): g-e decision threshold
          - "temperature_mK" (float): estimated temperature in mK
    out_folder : str
        Directory where the .png should be saved.
    """
    print('Processing plots...')

    ig = rec["ig_new"]                 # rotated SSF I values
    thresh = rec["pop_threshold"]      # data_threshold
    temp_mk = rec["temperature_mK"]

    numbins = round(math.sqrt(ssf_steps))

    fig, ax = plt.subplots()
    bin_edges = np.histogram_bin_edges(ig, bins=numbins)

    ax.hist(ig, bins=bin_edges, alpha=0.3, color="grey", label="all shots", zorder=1)
    ax.hist(ig[ig <= thresh], bins=bin_edges, alpha=0.7, label="|g> data", color="blue", zorder=2)
    ax.hist(ig[ig >  thresh], bins=bin_edges, alpha=0.7, label="|e> leakage", color="red",  zorder=3)

    ax.axvline(thresh, linestyle="--", color="black", label=f"ssf g-e threshold={thresh:.2f}")

    ax.set_title(f"Method: g AND e-state double gaussian fit ; Q{q_key + 1}; Temp= {temp_mk:.2f} mK")
    ax.set_xlabel("$I_g$' and $I_e$'")
    ax.set_ylabel("Counts")
    ax.legend()

    os.makedirs(out_folder, exist_ok=True)
    dataset = str(rec["dataset"]).replace(":", "-").replace("/", "-")
    fname = os.path.join(out_folder, f"Q{q_key + 1}_SSF_ge_threshold_split_{dataset}.png")
    fig.savefig(fname, dpi=200)
    plt.close(fig)
################################################ Combined RPM and SSF Analysis #####################################################
def Qtemps_vs_time_comb_methods(all_qubit_temperatures_ssf_g, all_qubit_timestamps_ssf_g,
                                all_qubit_temps_ssf_errs_g, all_qubit_temperatures_ssf_ge,
                                all_qubit_timestamps_ssf_ge,
                                all_qubit_temps_ssf_errs_ge, out_dir, all_files_Qtemp_results_RPMs, number_of_qubits,
                                restrict_time_xaxis=False, plot_extra_event_lines=False, rad_events_plot_lines=True,
                                plot_error_bars=False):
    """
    Plots qubit temperatures vs time for two qubits, using temperature data obtained using these three methods:
    1. Rabi population measurements
    2. Fitting the ssf prepared ground state data to a double gaussian and using the means of the two gaussians to calculate
        the midpoint and use that as the population threshold.
    3. Fitting the ssf prepared ground state data AND the prepared excited state data to a double gaussian and using the means of
        the two gaussians to calculate the midpoint and use that as the population threshold (this represents the ssf g-e threshold).

    This function returns a plot that contains two rows (one for each qubit) showcasing the results for each method in a
    separate subplot (column).
    """

    colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink']
    os.makedirs(out_dir, exist_ok=True)
    err_filter = 200  # used to filter out datapoints with an error above this value

    # Processing RPMs Qubit Temperature Results and putting it into dicts:
    times_RPM = {q: [] for q in range(number_of_qubits)}
    temps_RPM = {q: [] for q in range(number_of_qubits)}
    errs_RPM = {q: [] for q in range(number_of_qubits)}

    for rec in all_files_Qtemp_results_RPMs:
        for q in range(number_of_qubits):
            d = rec['qubits'].get(q)
            if not d:  # no data
                continue

            if d['T_mK_err'] <= err_filter:  # Only keep if T_mK_err <= 300 mK
                err_rpm = d['T_mK_err']
                errs_RPM[q].append(err_rpm)
                t = datetime.datetime.fromtimestamp(d['date'])
                times_RPM[q].append(t)
                temps_RPM[q].append(d['T_mK'])

    # SSF Qubit Temperature data for method that uses g-state double gauss threshold as population threshold
    times_ssf_g = {
        q: [t for t, e in zip(all_qubit_timestamps_ssf_g[q], all_qubit_temps_ssf_errs_g[q]) if e <= err_filter]
        for q in all_qubit_temperatures_ssf_g
    }
    temps_ssf_g = {
        q: [y for y, e in zip(all_qubit_temperatures_ssf_g[q], all_qubit_temps_ssf_errs_g[q]) if e <= err_filter]
        for q in all_qubit_temperatures_ssf_g
    }
    errs_ssf_g = {
        q: [e for e in all_qubit_temps_ssf_errs_g[q] if e <= err_filter]
        for q in all_qubit_temperatures_ssf_g
    }

    # SSF Qubit Temperature data for method that uses g-e ssf threshold as population threshold
    # This data is filtered (has temperature errors below err_filter)
    times_ssf_ge = {
        q: [t for t, e in zip(all_qubit_timestamps_ssf_ge[q], all_qubit_temps_ssf_errs_ge[q]) if e <= err_filter]
        for q in all_qubit_temperatures_ssf_ge
    }
    temps_ssf_ge = {
        q: [y for y, e in zip(all_qubit_temperatures_ssf_ge[q], all_qubit_temps_ssf_errs_ge[q]) if e <= err_filter]
        for q in all_qubit_temperatures_ssf_ge
    }
    errs_ssf_ge = {
        q: [e for e in all_qubit_temps_ssf_errs_ge[q] if e <= err_filter]
        for q in all_qubit_temperatures_ssf_ge
    }

    # ----------- Plot only a certain range of dates/time (only goes into effect if restrict_time_xaxis is set to true)
    if restrict_time_xaxis:
        window_start = datetime.datetime(2025, 4, 18, 0, 0)
        window_end = datetime.datetime(2025, 5, 4, 23, 59)

    # ---------- Radiation source events
    rad_events = []
    if rad_events_plot_lines:
        rad_events = [
            (datetime.datetime(2025, 4, 21, 12, 35), "Co-60"),
            (datetime.datetime(2025, 4, 23, 12, 53), "Cs-137"),
            (datetime.datetime(2025, 4, 28, 9, 40), "Cs-137 closer"),
            (datetime.datetime(2025, 5, 4, 18, 20), "Cs-137 removed"),
        ]

    # -------------- Plotting
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True, sharex=True, constrained_layout=True)
    col_titles = ["Method #1: Rabi Pop. Meas.", "Method #2: g-state double gaussian",
                  "Method #3: g & e-state double gaussian"]

    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=16, pad=12)

    # date formatter
    date_fmt = DateFormatter('%m-%d-%H')

    # Plot each qubit (rows) x method (cols)
    for row, q in enumerate([0, 4]):  # Q1 and Q5
        for col in range(3):
            ax = axes[row, col]

            if col == 0:
                ts, ys, es = times_RPM[q], temps_RPM[q], errs_RPM[q]
            elif col == 1:
                ts, ys, es = times_ssf_g.get(q, []), temps_ssf_g.get(q, []), errs_ssf_g.get(q, [])
            else:
                ts, ys, es = times_ssf_ge.get(q, []), temps_ssf_ge.get(q, []), errs_ssf_ge.get(q, [])

            if not ts or not ys:
                ax.set_visible(False)
                continue

            # scatter
            color = colors[q % len(colors)]
            if plot_error_bars:
                ax.errorbar(
                    ts,
                    ys,
                    yerr=es,
                    fmt='o',
                    capsize=4,
                    markersize=5,
                    color=color,
                    ecolor=color,
                    label=f"Q{q + 1}"
                )
            else:
                ax.scatter(
                    ts,
                    ys,
                    s=40,
                    alpha=0.7,
                    color=color,
                    label=f"Q{q + 1}"
                )

            # qubit label
            ax.text(0.02, 0.95, f"Q{q + 1}", transform=ax.transAxes, fontsize=14, fontweight='bold', va='top')

            # # individual x-axis formatting
            # ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            # ax.xaxis.set_major_formatter(date_fmt)
            # plt.setp(ax.get_xticklabels(), rotation=45, fontsize=10)

            # y-axis on leftmost col
            if col == 0:
                ax.set_ylabel("Temp (mK)", fontsize=12)
            # x-axis on bottom row
            if row == 1:
                ax.set_xlabel("Time", fontsize=12)

            ax.set_ylim(50, 950)
            ax.grid(False)

            # apply time window
            if restrict_time_xaxis:
                ax.set_xlim(window_start, window_end)

            # add radiation lines
            for t_evt, lbl in rad_events:
                ax.axvline(t_evt, color='black', linestyle='--', linewidth=1)
                ax.text(t_evt, ax.get_ylim()[1] * 0.9, lbl, rotation=90, va='top', ha='right', fontsize=9)

    locator = mdates.AutoDateLocator()
    for ax in axes.flatten():
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(date_fmt)
        ax.tick_params(axis='x', labelrotation=45, labelsize=10)

    fig.suptitle("Qubit Temperatures vs Time", fontsize=18)
    paramvstime_dir = os.path.join(out_dir, "params_vs_time")
    os.makedirs(paramvstime_dir, exist_ok=True)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(paramvstime_dir, f"Qtemps_vs_Time_methods_comparisons_{stamp}.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("Plot saved in: ", out_path)

def Qtemps_vs_time_comb_2subplts(all_qubit_temperatures_ssf_g, all_qubit_timestamps_ssf_g,
                                 all_qubit_temperatures_ssf_ge,
                                 all_qubit_timestamps_ssf_ge, out_dir: str, all_files_Qtemp_results_RPMs, number_of_qubits,
                                 restrict_time_xaxis=False,
                                 plot_extra_event_lines=False, rad_events_plot_lines=False):
    """
    Plots qubit temperatures vs time for two qubits (set up for Q1 and Q5), using temperature data obtained using these three methods:
    1. Rabi population measurements
    2. Fitting the ssf prepared ground state data to a double gaussian and using the means of the two gaussians to calculate
        the midpoint and use that as the population threshold.
    3. Fitting the ssf prepared ground state data AND the prepared excited state data to a double gaussian and using the means of
        the two gaussians to calculate the midpoint and use that as the population threshold (this represents the ssf g-e threshold).

    This function returns a plot that contains two rows (one for each qubit) showcasing the results for each method in a
    SINGLE subplot for each qubit (so just 1 column).
    """

    os.makedirs(out_dir, exist_ok=True)

    # Build rabi population measurement (RPM) data dicts
    num_qubits = number_of_qubits
    times_RPM = {q: [] for q in range(num_qubits)}
    temps_RPM = {q: [] for q in range(num_qubits)}
    for rec in all_files_Qtemp_results_RPMs:
        for q, lst in times_RPM.items():
            d = rec["qubits"].get(q)
            if d:
                t = datetime.datetime.fromtimestamp(d["date"])
                times_RPM[q].append(t)
                temps_RPM[q].append(d["T_mK"])

    # SSF data (methods #2 and #3)
    times_g = all_qubit_timestamps_ssf_g
    temps_g = all_qubit_temperatures_ssf_g
    times_ge = all_qubit_timestamps_ssf_ge
    temps_ge = all_qubit_temperatures_ssf_ge

    # Optional time window (only goes into effect if restrict_time_xaxis = True)
    if restrict_time_xaxis:
        window_start = datetime.datetime(2025, 4, 18, 0, 0)
        window_end = datetime.datetime(2025, 5, 4, 23, 59)

    # Radiation-event lines, optional too.
    rad_events = []
    if rad_events_plot_lines:
        rad_events = [
            (datetime.datetime(2025, 4, 21, 12, 35), "Co-60"),
            (datetime.datetime(2025, 4, 23, 12, 53), "Cs-137"),
            (datetime.datetime(2025, 4, 28, 9, 40), "Cs-137 closer"),
            (datetime.datetime(2025, 5, 4, 18, 20), "Cs-137 removed"),
        ]

    # Two subplots
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    date_fmt = DateFormatter('%m-%d-%H')

    methods = [
        ("RPM Pop. Meas.", times_RPM, temps_RPM, "orange"),
        ("SSF g-only", times_g, temps_g, "blue"),
        ("SSF g+e", times_ge, temps_ge, "red")
    ]

    # Plot per qubit
    for ax, q in zip(axes, [0, 4]):  # Q1 (0) and Q5 (4)
        for label, tdict, ydict, color in methods:
            ts = tdict.get(q, [])
            ys = ydict.get(q, [])
            if ts and ys:
                ax.scatter(ts, ys,
                           label=label,
                           s=30,
                           alpha=0.8,
                           edgecolors='k',
                           color=color)

        ax.set_title(f"Q{q + 1}", loc="left", fontsize=14, fontweight="bold")
        ax.set_ylabel("Temp (mK)")
        ax.grid(False)

        # common x-formatter
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(date_fmt)
        ax.tick_params(axis='x', rotation=45, labelsize=10)

        if restrict_time_xaxis:
            ax.set_xlim(window_start, window_end)

        # radiation events
        for t_evt, lbl in rad_events:
            ax.axvline(t_evt, color='gray', linestyle='--', linewidth=1)
            ax.text(t_evt, ax.get_ylim()[1] * 0.9,
                    lbl, rotation=90,
                    va='top', ha='right', fontsize=9)

        ax.legend(loc="upper left", fontsize=10)

    axes[-1].set_xlabel("Time")
    fig.suptitle("Qubit Temperatures vs Time", fontsize=16)

    # Save
    paramvstime_dir = os.path.join(out_dir, "params_vs_time")
    os.makedirs(paramvstime_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(paramvstime_dir, f"Qtemps_TwoMethodsCompare_{stamp}.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved combined methods plot in: ", out_path)
    
################################################################
def Pe_vs_time_comb_methods(all_files_Qtemp_results_RPMs, fit_results_g, fit_results_ge, out_dir,
                            restrict_time_xaxis=False, plot_extra_event_lines=False, rad_events_plot_lines=False):
    """
    Plots thermal population (Pe) vs time for two qubits, using data obtained using these three methods:
    1. Rabi population measurements
    2. Fitting the ssf prepared ground state data to a double gaussian and using the means of the two gaussians to calculate
        the midpoint and use that as the population threshold.
    3. Fitting the ssf prepared ground state data AND the prepared excited state data to a double gaussian and using the means of
        the two gaussians to calculate the midpoint and use that as the population threshold (this represents the ssf g-e threshold).

    This function returns a plot that contains two rows (one for each qubit) showcasing the results for each method in a
    separate subplot (column).
    """
    os.makedirs(out_dir, exist_ok=True)
    date_fmt = DateFormatter('%m-%d-%H')

    # Extract RPM Pe data into dicts
    num_qubits = number_of_qubits
    times_RPM = {q: [] for q in range(num_qubits)}
    pops_RPM = {q: [] for q in range(num_qubits)}
    for rec in all_files_Qtemp_results_RPMs:
        for q, d in rec['qubits'].items():
            # d contains 'date' and 'P_e'
            t = datetime.datetime.fromtimestamp(d['date'])
            times_RPM[q].append(t)
            pops_RPM[q].append(d['P_e'])

    # Gather SSF-g and SSF-g+e Pe data from fit_results
    times_g = {q: [r['timestamp'] for r in lst] for q, lst in fit_results_g.items()}
    pops_g = {q: [r['Pe'] for r in lst] for q, lst in fit_results_g.items()}
    times_ge = {q: [r['timestamp'] for r in lst] for q, lst in fit_results_ge.items()}
    pops_ge = {q: [r['Pe'] for r in lst] for q, lst in fit_results_ge.items()}

    # Optional time window
    if restrict_time_xaxis:
        window_start = datetime.datetime(2025, 4, 18, 0, 0)
        window_end = datetime.datetime(2025, 5, 4, 23, 59)

    # Also optional, Radiation events
    rad_events = []
    if rad_events_plot_lines:
        rad_events = [
            (datetime.datetime(2025, 4, 21, 12, 35), "Co-60"),
            (datetime.datetime(2025, 4, 23, 12, 53), "Cs-137"),
            (datetime.datetime(2025, 4, 28, 9, 40), "Cs-137 closer"),
            (datetime.datetime(2025, 5, 4, 18, 20), "Cs-137 removed"),
        ]

    # Create 2x3 subplot grid
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True, sharex=True, constrained_layout=True)
    col_titles = ["Method #1: Rabi Pop. Meas.",
                  "Method #2: SSF g-only",
                  "Method #3: SSF g+e"]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=16, pad=12)

    # Plot each qubit (rows) x method (cols)
    method_data = [
        (times_RPM, pops_RPM, 'orange'),
        (times_g, pops_g, 'blue'),
        (times_ge, pops_ge, 'red')]

    for row, q in enumerate([0, 4]):  # Q1 and Q5
        for col, (t_dict, p_dict, color) in enumerate(method_data):
            ax = axes[row, col]
            ts = t_dict.get(q, [])
            ps = p_dict.get(q, [])
            if ts and ps:
                ax.scatter(ts, ps,
                           s=40, alpha=0.8,
                           edgecolors='k', color=color)

            ax.text(0.02, 0.95, f"Q{q + 1}",
                    transform=ax.transAxes,
                    fontsize=14, fontweight='bold', va='top')
            ax.set_ylabel("Pe" if col == 0 else "")
            if row == 1:
                ax.set_xlabel("Time")
            ax.set_ylim(0, 1)
            ax.grid(False)

            # apply shared x-axis ticks & labels
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.xaxis.set_major_formatter(date_fmt)
            ax.tick_params(axis='x', rotation=45, labelsize=10)

            if restrict_time_xaxis:
                ax.set_xlim(window_start, window_end)

            if rad_events_plot_lines:
                for t_evt, lbl in rad_events:
                    ax.axvline(t_evt, color='gray', linestyle='--', linewidth=1)
                    ax.text(t_evt, ax.get_ylim()[1] * 0.9,
                            lbl, rotation=90, va='top', ha='right', fontsize=9)

    fig.suptitle("Thermal Population vs Time", fontsize=18)

    # Save
    paramvstime_dir = os.path.join(out_dir, "params_vs_time")
    os.makedirs(paramvstime_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(paramvstime_dir, f"Pe_vs_Time_comb_methods_{stamp}.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Plot saved in: ", out_path)

def Pe_vs_time_comb_2subplts(all_files_Qtemp_results_RPMs: list, fit_results_g: dict, fit_results_ge: dict,
                             out_dir: str,
                             restrict_time_xaxis: bool = False, plot_extra_event_lines: bool = False,
                             rad_events_plot_lines: bool = False):
    """
    Plots thermal populations vs time for two qubits (set up for Q1 and Q5), using data obtained via these three methods:
    1. Rabi population measurements
    2. Fitting the ssf prepared ground state data to a double gaussian and using the means of the two gaussians to calculate
        the midpoint and use that as the population threshold.
    3. Fitting the ssf prepared ground state data AND the prepared excited state data to a double gaussian and using the means of
        the two gaussians to calculate the midpoint and use that as the population threshold (this represents the ssf g-e threshold).

    This function returns a plot that contains two rows (one for each qubit) showcasing the results for each method in a
    SINGLE subplot for each qubit (so just 1 column).
    """

    os.makedirs(out_dir, exist_ok=True)
    # transforms rabi population measurement (RPM) P_e data into dictionaries
    num_qubits = number_of_qubits
    times_RPM = {q: [] for q in range(num_qubits)}
    pops_RPM = {q: [] for q in range(num_qubits)}
    for rec in all_files_Qtemp_results_RPMs:
        for q in range(num_qubits):
            d = rec["qubits"].get(q)
            if not d:
                continue
            t = datetime.datetime.fromtimestamp(d["date"])
            times_RPM[q].append(t)
            pops_RPM[q].append(d["P_e"])

    # SSF-g P_e data: fit_results_g[q] is a list of dicts with keys "timestamp" and "Pe"
    times_g = {}
    pops_g = {}
    for q, lst in fit_results_g.items():
        times_g[q] = [item["timestamp"] for item in lst]
        pops_g[q] = [item["Pe"] for item in lst]

    # SSF-g+e P_e data:
    times_ge = {}
    pops_ge = {}
    for q, lst in fit_results_ge.items():
        times_ge[q] = [item["timestamp"] for item in lst]
        pops_ge[q] = [item["Pe"] for item in lst]

    # Optional time window
    if restrict_time_xaxis:
        window_start = datetime.datetime(2025, 4, 18, 0, 0)
        window_end = datetime.datetime(2025, 5, 4, 23, 59)

    # Optional Radiation events
    rad_events = []
    if rad_events_plot_lines:
        rad_events = [
            (datetime.datetime(2025, 4, 21, 12, 35), "Co-60"),
            (datetime.datetime(2025, 4, 23, 12, 53), "Cs-137"),
            (datetime.datetime(2025, 4, 28, 9, 40), "Cs-137 closer"),
            (datetime.datetime(2025, 5, 4, 18, 20), "Cs-137 removed"),
        ]

    # 2-row subplots
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    date_fmt = DateFormatter('%m-%d-%H')

    methods = [
        ("RPM Pop. Meas.", times_RPM, pops_RPM, "orange"),
        ("SSF g-only", times_g, pops_g, "blue"),
        ("SSF g+e", times_ge, pops_ge, "red")
    ]

    # Plot for Q1 & Q5
    for ax, q in zip(axes, [0, 4]):
        for label, tdict, pdict, color in methods:
            ts = tdict.get(q, [])
            ps = pdict.get(q, [])
            if ts and ps:
                ax.scatter(
                    ts, ps,
                    label=label,
                    s=30, alpha=0.8,
                    edgecolors='k',
                    color=color
                )

        ax.set_title(f"Q{q + 1}", loc="left", fontsize=14, fontweight="bold")
        ax.set_ylabel("Thermal Population ($P_e$)", fontsize=12)
        ax.set_ylim(0, 1)
        ax.grid(False)

        # x-axis formatting
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(date_fmt)
        ax.tick_params(axis='x', rotation=45, labelsize=10)

        if restrict_time_xaxis:
            ax.set_xlim(window_start, window_end)

        # radiation lines
        for t_evt, lbl in rad_events:
            ax.axvline(t_evt, color='gray', linestyle='--', linewidth=1)
            ax.text(t_evt,
                    ax.get_ylim()[1] * 0.9,
                    lbl,
                    rotation=90,
                    va='top',
                    ha='right',
                    fontsize=9)

        ax.legend(loc="upper left", fontsize=10)

    axes[-1].set_xlabel("Time", fontsize=12)
    fig.suptitle("Thermal Population vs Time (Q1 & Q5)", fontsize=16)

    # Save
    paramvstime_dir = os.path.join(out_dir, "params_vs_time")
    os.makedirs(paramvstime_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = os.path.join(paramvstime_dir, f"Pe_vsTime_comb_methods_singleplot_2qubits_{stamp}.png")
    fig.savefig(fname, dpi=200)
    plt.close(fig)
    print("Saved P_e plot in: ", fname)
