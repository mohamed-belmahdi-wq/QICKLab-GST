"""
AnaT2R.py

This fits Ramsey fringe data to provide the T2 Ramsey time. It also calculates detuning errors.

Dependencies:
    - AnalysisClass, datahandling, datetime, fit_tools, numpy, os, plotting

Usage:
    Import the module and use the functions such as AnaT2R, t2r_demo, avg_if_2d, load_all, run_analysis and others as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os, datetime
import numpy as np

from ..datahandling.datafile_tools import find_h5_files, load_h5_data, get_data_field
from .fit_tools.fit_tools import t2_fit
from .plotting.t2_plotting import plot_t2_results_individually
from .AnalysisClass import AnalysisClass

class AnaT2R(AnalysisClass):
    """
    Analysis class for T2 Ramsey on the |g>-->|e> transition.

    This class loads averaged I/Q vs delay time from a set of H5 files,
    fits each round with a Ramsey model to extract T2 and its uncertainty,
    and optionally plots selected rounds.
    """

    expt_name = "Ramsey_ge"
    datagroup = 'T2'
    folder = "study_data"

    required_ana_keys = []
    optional_ana_keys = ["plot_idxs"]

    def avg_if_2d(self, arr: np.ndarray):
        arr = np.asarray(arr)
        if arr.ndim == 2:
            return np.mean(arr, axis=0)
        return arr

    def load_all(self, verbose: bool = False):
        """Load I/Q (averaged over reps) and delay_times for all rounds/files.

        Returns a dict with keys: dates, n, steps, reps, delay_times, I, Q
        where I and Q are lists of 1D arrays of length `steps` (one per round).
        """
        analysis_data = {}

        # Find H5 files for this dataset
        h5_files, data_path, n = find_h5_files(
            self.data_dir,
            self.dataset,
            self.expt_name,
            qubit_index=self.qubit_index if self.folder == "optimization" else None,
            folder=self.folder)

        dates = []
        I = []
        Q = []

        delay_times = None

        for i, h5_file in enumerate(h5_files):
            # Load H5 file into a dict
            load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup, save_r=1)

            if i == 0:
                delay_times = get_data_field(load_data, self.datagroup, self.qubit_index, 'Delay Times')
                delay_times = np.asarray(delay_times).ravel()

            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
            dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))

            I_round = get_data_field(load_data, self.datagroup, self.qubit_index, 'I')
            Q_round = get_data_field(load_data, self.datagroup, self.qubit_index, 'Q')

            I.append(self.avg_if_2d(I_round))
            Q.append(self.avg_if_2d(Q_round))

        if verbose:
            print("I(list length):", len(I), "Q(list length):", len(Q))

        analysis_data["dates"] = dates
        analysis_data["n"] = n
        analysis_data["delay_times"] = delay_times
        analysis_data["I"] = I
        analysis_data["Q"] = Q

        # save the full H5 paths so the aggregator can copy them out to be used for analysis/debugging
        analysis_data["h5_files"] = [os.path.join(data_path, f) for f in h5_files]

        self.analysis_data = analysis_data
        return analysis_data

    def run_analysis(self, verbose: bool = False):
        """Fit every round's I/Q vs delay to extract T2 and error."""
        analysis_result = {}

        I_all = self.analysis_data["I"]
        Q_all = self.analysis_data["Q"]
        delay_times = self.analysis_data["delay_times"]
        n = self.analysis_data["n"]

        t2r_list = np.zeros(n)
        t2r_errs = np.zeros(n)
        fits = [None] * n
        plot_sigs = [None] * n

        plot_idxs = [] if "plot_idxs" not in self.ana_params else self.ana_params["plot_idxs"]

        for rnd in range(n):
            fit, t2r_est, t2r_err, plot_sig = self.t2r_fit(I_all[rnd], Q_all[rnd], delay_times, rnd, n,
                                                           plot=(rnd in plot_idxs))
            fits[rnd] = fit
            plot_sigs[rnd] = plot_sig
            t2r_list[rnd] = t2r_est
            t2r_errs[rnd] = t2r_err

        analysis_result["t2r"] = t2r_list.tolist()
        analysis_result["t2r_errs"] = t2r_errs.tolist()
        analysis_result["fits"] = fits
        analysis_result["plot_sigs"] = plot_sigs

        self.analysis_result = analysis_result
        return analysis_result


    def get_round(self, round, plot= False):
        """fit and (optionally) plot a single round."""
        return self.get_t2r_in_round(
            self.analysis_data["delay_times"],
            self.analysis_data["I"],
            self.analysis_data["Q"],
            self.analysis_data["n"],
            round,
            plot=plot)

    def t2r_fit(self, I: np.ndarray, Q: np.ndarray, delay_times: np.ndarray, round, n, plot= False):
        """Fit a single round's I/Q vs delay with Ramsey model via `t2_fit`."""
        fit, t2r_est, t2r_err, plot_sig = t2_fit(delay_times, I, Q)

        title = (f"dataset {self.dataset} qubit {self.qubit_index + 1} round {round + 1} of {n}: "
                f"T2R = {t2r_est:.3f} +/- {t2r_err:.3f} us")

        if plot:
            save_figs = True
            plot_t2_results_individually(
                I,
                Q,
                delay_times,
                t2r_est,
                t2r_err,
                round,
                plot_sig,
                config=None,
                fig_quality=100,
                qubit_index=self.qubit_index,
                fit=fit,
                outer_folder=getattr(self, 'outerFolder', None),
                expt_name=self.expt_name,
                plot_fit=True,
                save_figs=save_figs,
                title=title)

        return fit, t2r_est, t2r_err, plot_sig

    def get_t2r_in_round(self, delay_times, I_all, Q_all, n, round, plot= False):
        I_r = I_all[round]
        Q_r = Q_all[round]
        fit, t2r_est, t2r_err, plot_sig = self.t2r_fit(I_r, Q_r, delay_times, round, n, plot=plot)
        return fit, t2r_err, t2r_est

    def get_all_t2r(self, delay_times, I_all, Q_all, n, plot_idxs=None):
        if plot_idxs is None:
            plot_idxs = []
        t2r_list = np.zeros(n)
        t2r_errs = np.zeros(n)
        for round in range(n):
            _, t2r_errs[round], t2r_list[round] = self.get_t2r_in_round(
                delay_times, I_all, Q_all, n, round, plot=(round in plot_idxs))
        return t2r_list.tolist(), t2r_errs.tolist()

def t2r_demo(data_dir, dataset='2025-04-15_21-24-46', QubitIndex=0, plot_idxs=[]):
    ana_params = {"plot_idxs": plot_idxs}
    t2r = AnaT2R(data_dir, dataset, QubitIndex, ana_params=ana_params)
    data = t2r.load_all(verbose=True)
    result = t2r.run_analysis(verbose=True)
    t2r.cleanup()
    del t2r
    return data["dates"], result["t2r"], result["t2r_errs"]
