"""
AnaT2E.py

This fits a decaying curve to Hahn echo data. It determines the T2 echo time.

Dependencies:
    - AnalysisClass, datahandling, datetime, fit_tools, numpy, os, plotting

Usage:
    Import the module and use the functions such as AnaT2E, t2e_demo, avg_if_2d, load_all, run_analysis and others as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os, datetime
import numpy as np

from ..datahandling.datafile_tools import find_h5_files, load_h5_data, get_data_field
from .fit_tools.fit_tools import t2_fit
from .plotting.t2_plotting import plot_t2_results_individually
from .AnalysisClass import AnalysisClass

class AnaT2E(AnalysisClass):
    """
    Spin-echo T2 analysis on the |g>-->|e> transition.

    Loads averaged I/Q vs total delay from H5 files in datagroup 'T2E',
    fits each round using t2_fit, and optionally plots selected rounds.
    """

    expt_name = "SpinEcho_ge"
    datagroup = "T2E"
    folder = "study_data"

    required_ana_keys = []
    optional_ana_keys = ["plot_idxs"]

    def avg_if_2d(self, arr: np.ndarray):
        arr = np.asarray(arr)
        if arr.ndim == 2:
            return np.mean(arr, axis=0)
        return arr

    def load_all(self, verbose: bool = False):
        """
        Load I/Q (averaged over reps if needed) and delay_times for all rounds/files.

        Returns a dict with keys: dates, n, delay_times, I, Q
        where I and Q are lists of 1D arrays (one per round).
        """
        analysis_data = {}

        h5_files, data_path, n = find_h5_files(
            self.data_dir,
            self.dataset,
            self.expt_name,
            qubit_index=self.qubit_index if self.folder == "optimization" else None,
            folder=self.folder)

        dates, I_list, Q_list = [], [], []
        delay_times = None

        for i, h5_file in enumerate(h5_files):
            path = os.path.join(data_path, h5_file)
            load_data = load_h5_data(path, self.datagroup, save_r=1)

            if i == 0:
                delay_times = get_data_field(load_data, self.datagroup, self.qubit_index, "Delay Times")
                delay_times = np.asarray(delay_times).ravel()

            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, "Dates")
            dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))

            I_round = get_data_field(load_data, self.datagroup, self.qubit_index, "I")
            Q_round = get_data_field(load_data, self.datagroup, self.qubit_index, "Q")

            I_list.append(self.avg_if_2d(I_round))
            Q_list.append(self.avg_if_2d(Q_round))

        if verbose:
            print("I(list length):", len(I_list), "Q(list length):", len(Q_list))

        analysis_data["dates"] = dates
        analysis_data["n"] = n
        analysis_data["delay_times"] = delay_times
        analysis_data["I"] = I_list
        analysis_data["Q"] = Q_list

        # save the full H5 paths so the aggregator can copy them out to be used for analysis/debugging
        analysis_data["h5_files"] = [os.path.join(data_path, f) for f in h5_files]

        self.analysis_data = analysis_data
        return analysis_data

    def run_analysis(self, verbose: bool = False):
        """Fit every round's I/Q vs delay to extract T2 (echo) and error."""
        analysis_result = {}

        I_all = self.analysis_data["I"]
        Q_all = self.analysis_data["Q"]
        delay_times = self.analysis_data["delay_times"]
        n = self.analysis_data["n"]

        t2e_list = np.zeros(n)
        t2e_errs = np.zeros(n)
        fits = [None] * n
        plot_sigs = [None] * n

        plot_idxs = [] if "plot_idxs" not in self.ana_params else self.ana_params["plot_idxs"]

        for rnd in range(n):
            fit, t2e_est, t2e_err, plot_sig = self.t2e_fit(
                I_all[rnd], Q_all[rnd], delay_times, rnd, n, plot=(rnd in plot_idxs))
            fits[rnd] = fit
            plot_sigs[rnd] = plot_sig
            t2e_list[rnd] = t2e_est
            t2e_errs[rnd] = t2e_err

        analysis_result["t2e"] = t2e_list.tolist()
        analysis_result["t2e_errs"] = t2e_errs.tolist()
        analysis_result["fits"] = fits
        analysis_result["plot_sigs"] = plot_sigs

        self.analysis_result = analysis_result
        return analysis_result

    def get_round(self, round, plot=False):
        """Fit and (optionally) plot a single round."""
        return self.get_t2e_in_round(
            self.analysis_data["delay_times"],
            self.analysis_data["I"],
            self.analysis_data["Q"],
            self.analysis_data["n"],
            round,
            plot=plot)

    def t2e_fit(self, I: np.ndarray, Q: np.ndarray, delay_times: np.ndarray, round, n, plot=False):
        """Fit a single round's I/Q vs delay via `t2_fit` (echo)."""
        fit, t2e_est, t2e_err, plot_sig = t2_fit(delay_times, I, Q)

        title = (
            f"dataset {self.dataset} qubit {self.qubit_index + 1} round {round + 1} of {n}: "
            f"T2E = {t2e_est:.3f} +/- {t2e_err:.3f} us")

        if plot:
            save_figs = True
            plot_t2_results_individually(
                I, Q, delay_times,
                t2e_est, t2e_err,
                round, plot_sig,
                config=None,
                fig_quality=100,
                qubit_index=self.qubit_index,
                fit=fit,
                outer_folder=getattr(self, "outerFolder", None),
                expt_name=self.expt_name,
                plot_fit=True,
                save_figs=save_figs,
                title=title
            )

        return fit, t2e_est, t2e_err, plot_sig

    def get_t2e_in_round(self, delay_times, I_all, Q_all, n, round, plot=False):
        I_r = I_all[round]
        Q_r = Q_all[round]
        fit, t2e_est, t2e_err, plot_sig = self.t2e_fit(I_r, Q_r, delay_times, round, n, plot=plot)
        return fit, t2e_err, t2e_est

    def get_all_t2e(self, delay_times, I_all, Q_all, n, plot_idxs=None):
        if plot_idxs is None:
            plot_idxs = []
        t2e_list = np.zeros(n)
        t2e_errs = np.zeros(n)
        for round in range(n):
            _, t2e_errs[round], t2e_list[round] = self.get_t2e_in_round(
                delay_times, I_all, Q_all, n, round, plot=(round in plot_idxs))
        return t2e_list.tolist(), t2e_errs.tolist()


def t2e_demo(data_dir, dataset="2025-04-15_21-24-46", QubitIndex=0, plot_idxs=[]):
    ana_params = {"plot_idxs": plot_idxs}
    t2e = AnaT2E(data_dir, dataset, QubitIndex, ana_params=ana_params)
    data = t2e.load_all(verbose=True)
    result = t2e.run_analysis(verbose=True)
    t2e.cleanup()
    del t2e
    return data["dates"], result["t2e"], result["t2e_errs"]
