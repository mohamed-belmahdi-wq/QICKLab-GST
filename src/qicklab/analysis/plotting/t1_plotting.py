"""
t1_plotting.py

This takes T1 relaxation data and plots exponential decay curves. It makes tracking energy loss clear.

Dependencies:
    - matplotlib, os

Usage:
    Import the module and use the functions such as plot_t1_simple, plot_t1_results_individually, plot_normalized_residuals as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import os
import matplotlib.pyplot as plt

def plot_t1_simple(signal, delay_times, fitcurve=None, title=None, ax=None, per_pt_errs=None, save_fig=False, save_plt_dir=""):
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if per_pt_errs is None:
        ax.plot(delay_times, signal, label='data')
    else:
        ax.errorbar(
            delay_times,
            signal,
            yerr=per_pt_errs,  # array of per-point uncertainties
            fmt='o-',
            label='data')

    if fitcurve is not None: ax.plot(delay_times, fitcurve, color = 'red', label='exponential fit')
    ax.set_xlabel('Delay Time [us]')
    ax.set_ylabel('P(e)')
    ax.legend()
    if title is not None: ax.set_title(title)

    if save_fig:
        fig.suptitle(f"REJECTED: {title}", fontsize=10)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        fname = os.path.join(save_plt_dir,f"REJECTED_t1_plot_{timestamp}.png")
        fig.savefig(fname, dpi=160, bbox_inches="tight")
        plt.close(fig)

    return fig, ax

def plot_t1_results_individually(I, Q, delay_times, energy_transition, title_start_addition='', t1_fit_curve=None, T1_est=None, T1_err=None,
                                 plot_sig=None, qubit_index=None, outer_folder=None, expt_name=None,
                                 h5_filename=None, fig_quality=100, thresholding = False, plot_fit=True, save_figs=True, title = None):
    """
    Plots I and Q data versus delay time and overlays the T1 exponential fit on the
    appropriate subplot.

    The plot is saved to a subfolder (outer_folder/expt_name) with a filename based on h5_filename.
    """
    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    if energy_transition is None or not isinstance(energy_transition, str) or not energy_transition.strip():
        raise ValueError("transition must be a non-empty string like 'ge', 'ef', or 'fh'.")

    energy_transition = energy_transition.strip().lower()

    if thresholding:
        fig, ax1 = plt.subplots(1, 1, figsize=(10, 8), sharex=True)
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    plt.rcParams.update({'font.size': 18})

    # Plot I data.
    ax1.plot(delay_times, I, label='I', linewidth=2)
    if thresholding:
        ax1.set_ylabel("First excited state / Ground State", fontsize=20)
    else:
        ax1.set_ylabel("I Amplitude (a.u.)", fontsize=20)
    ax1.tick_params(axis='both', which='major', labelsize=16)
    ax1.legend()

    if not thresholding:
        # Plot Q data.
        ax2.plot(delay_times, Q, label='Q', linewidth=2)
        ax2.set_xlabel("Delay time (us)", fontsize=20)
        ax2.set_ylabel("Q Amplitude (a.u.)", fontsize=20)
        ax2.tick_params(axis='both', which='major', labelsize=16)
        ax2.legend()

    # Overlay the fitted exponential curve on the correct subplot.
    if plot_fit:
        if t1_fit_curve is not None and T1_est is not None:
            if plot_sig == 'I':
                ax1.plot(delay_times, t1_fit_curve, 'r--', label='Exponential Fit')
            elif plot_sig == 'Q' and not thresholding:
                ax2.plot(delay_times, t1_fit_curve, 'r--', label='Exponential Fit')

        else:
            print('t1_fit_curve or T1_est is missing')

    # Create and set the title.
    if title is None:
        final_title = title_start_addition
        if T1_est is not None:
            final_title += f", {energy_transition} T1 = {T1_est:.2f} us, err={T1_err:.2f}"
        plot_middle = (ax1.get_position().x0 + ax1.get_position().x1) / 2
        fig.text(plot_middle, 0.98, final_title, fontsize=24, ha='center', va='top')
    else:
        plot_middle = (ax1.get_position().x0 + ax1.get_position().x1) / 2
        fig.text(plot_middle, 0.98, title, fontsize=24, ha='center', va='top')

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)


    if save_figs:
        if outer_folder is None:
            raise ValueError("outer_folder must be provided to save the figure")
        # Create the experiment folder if needed.
        outerFolder_expt = os.path.join(outer_folder, expt_name)
        os.makedirs(outerFolder_expt, exist_ok=True)
        outerFolder_expt = os.path.join(outerFolder_expt, f'T1_{energy_transition}')
        os.makedirs(outerFolder_expt, exist_ok=True)
        outerFolder_expt = os.path.join(outerFolder_expt, f'Q{qubit_index}')
        os.makedirs(outerFolder_expt, exist_ok=True)

        # Use the base name of the h5 file (if provided) for naming the plot.
        if h5_filename is not None:
            base_name = os.path.basename(h5_filename).split('.')[0]
        else:
            base_name = "plot"
        file_name = os.path.join(outerFolder_expt, f"{base_name}_Q{qubit_index + 1}_{energy_transition}_T1_plot.png")
        fig.savefig(file_name, dpi=fig_quality, bbox_inches='tight')
        plt.close(fig)

def plot_normalized_residuals(r, bins=20, title="Normalized residuals"):
    """
    Plot the distribution of normalized residuals r = (data - model) / sigma.

    Parameters
    ----------
    r : array-like
        1D array of normalized residuals.
    bins : int
        Number of histogram bins.
    title : str
        Plot title.
    """
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]

    if r.size == 0:
        raise ValueError("No finite residuals to plot.")

    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))

    fig, ax = plt.subplots(figsize=(6, 4))

    # Histogram of residuals
    ax.hist(r, bins=bins, density=True, alpha=0.7)
    ax.set_xlabel(r"(data - model) / sigma")
    ax.set_ylabel("Probability density")
    ax.set_title(title + f"\nmean={mean_r:.2f}, sigma={std_r:.2f}")

    # Overlay a standard normal distribution N(0,1) for reference
    x_min = min(-3.5, r.min())
    x_max = max(3.5, r.max())
    x_plot = np.linspace(x_min, x_max, 300)
    y_std = (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * x_plot**2) # probability density function of a standard Gaussian

    ax.plot(x_plot, y_std, linewidth=2, linestyle="-", label="N(0,1) reference")
    ax.legend()

    fig.tight_layout()
    plt.show()
