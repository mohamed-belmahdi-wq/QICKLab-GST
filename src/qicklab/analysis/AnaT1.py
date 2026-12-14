"""
AnaT1.py

This takes T1 decay data and fits an exponential curve to it. It determines the T1 relaxation time in microseconds.

Dependencies:
    - AnalysisClass, analysis_specific_tools, datahandling, datetime, fit_tools, numpy, os, plotting, utils

Usage:
    Import the module and use the functions such as AnaT1, t1_demo, load_all, run_analysis, get_round and others as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os, datetime
import numpy as np

## QICKLAB methods
from ..datahandling.datafile_tools import find_h5_files, load_h5_data, get_data_field
from .analysis_tools.shot_tools  import rotate_and_threshold, process_shots, check_per_point_errs
from .fit_tools.fit_tools import fit_t1
from .plotting.t1_plotting import plot_t1_simple
from .plotting.ssf_plotting import plot_shots
from .AnalysisClass import AnalysisClass

class AnaT1(AnalysisClass):

    expt_name = "t1_ge"
    datagroup = 'T1'
    folder = "study_data"
    
    required_ana_keys = ["theta", "threshold"]
    optional_ana_keys = ["thresholding", "plot_idxs", "iminuit_fitting", "per_pt_errs"]

    def load_all(self, verbose=False):
        ## Create a container for the output
        analysis_data = {}

        ## Find all the H5 files for this dataset
        h5_files, data_path, n = find_h5_files(self.data_dir, self.dataset, self.expt_name, 
            qubit_index=self.qubit_index,
            folder=self.folder)

        dates = []
        I_shots = []
        Q_shots = []

        ## For each file in the dataset, load the data, pull specific data fields,
        ## and save it to the output dictonary.
        for i,h5_file in enumerate(h5_files):

            ## Load the selected H5 data into a dictionary, pull the frequency info from the first one
            load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup, save_r=1)

            if i==0:
                delay_times = get_data_field(load_data, self.datagroup, self.qubit_index, 'Delay Times')
                steps = len(delay_times)
                reps = int(len(get_data_field(load_data, self.datagroup, self.qubit_index, 'Ishots')) / steps)

            ## For every file add its I, Q, and P
            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
            dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))
            I_shots.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Ishots', steps=steps, reps=reps, steps_first=False))
            Q_shots.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Qshots', steps=steps, reps=reps, steps_first=False))

        if verbose: 
            print("I(shape):", np.shape(I_shots), "Q(shape):", np.shape(Q_shots))
            print("# Steps:", steps, "# Reps:", reps)

        ## Save the necessary data to the dictionary
        analysis_data["dates"] = dates
        analysis_data["n"] = n
        analysis_data["steps"] = steps
        analysis_data["reps"] = reps
        analysis_data["delay_times"] = delay_times
        analysis_data["I"] = I_shots
        analysis_data["Q"] = Q_shots

        # save the full H5 paths so the aggregator can copy them out to be used for analysis/debugging
        analysis_data["h5_files"] = [os.path.join(data_path, f) for f in h5_files]

        ## Save the output dictionary to the class instance and then return it
        self.analysis_data = analysis_data
        return analysis_data

    def run_analysis(self, verbose=False):
        ## Create a container for the output
        analysis_result = {}

        ## For each file in the dataset, use the information saved in self.analysis data to
        ## do something, and save it to the output dictonary.

        per_pt_errs = False if "per_pt_errs" not in self.ana_params else self.ana_params["per_pt_errs"]

        if per_pt_errs:
            t1_p_excited, t1_p_errs = self.process_shots(
                self.analysis_data["I"],
                self.analysis_data["Q"],
                self.analysis_data["n"],
                self.analysis_data["steps"],
            )

            t1s, t1_errs = self.get_all_t1(self.analysis_data["delay_times"], t1_p_excited, self.analysis_data["n"],
                        plot_idxs=[] if "plot_idxs" not in self.ana_params else self.ana_params["plot_idxs"],
                        p_errs = t1_p_errs,
                        iminuit_method=False if "iminuit_fitting" not in self.ana_params else self.ana_params["iminuit_fitting"],
                        verbose=verbose)

        else:
            t1_p_errs = None
            t1_p_excited = self.process_shots(
                self.analysis_data["I"] ,
                self.analysis_data["Q"] ,
                self.analysis_data["n"] ,
                self.analysis_data["steps"] ,
                )

            t1s, t1_errs = self.get_all_t1(self.analysis_data["delay_times"], t1_p_excited, self.analysis_data["n"],
                plot_idxs = [] if "plot_idxs" not in self.ana_params else self.ana_params["plot_idxs"],
                p_errs = None,
                iminuit_method = False if "iminuit_fitting" not in self.ana_params else self.ana_params["iminuit_fitting"],
                verbose = verbose)

        analysis_result["p_excited"] = t1_p_excited
        analysis_result["p_errs"] = t1_p_errs
        analysis_result["t1s"]  = t1s
        analysis_result["t1_errs"]  = t1_errs

        ## Save the output dictionary to the class instance and then return it
        self.analysis_result = analysis_result
        return analysis_result

    def get_round(self, rnd, plot=False, save_fig = False, save_plt_dir = "", iminuit_method = False, verbose = False):
        return self.get_t1_in_round( 
            self.analysis_data["delay_times"], 
            self.analysis_result["p_excited"], 
            self.analysis_data["n"], 
            rnd,
            self.analysis_result["p_errs"],
            plot=plot,
            save_fig=save_fig,
            save_plt_dir=save_plt_dir,
            iminuit_method = iminuit_method,
            verbose = verbose)

    def plot_shots(self, I_shots, Q_shots, delay_times, n, round=0, idx=10):

        this_I = I_shots[round][:,idx]
        this_Q = Q_shots[round][:,idx]

        # print(np.shape(this_I))

        i_new, q_new, states = rotate_and_threshold(this_I, this_Q, self.theta, self.threshold)

        title = (f'dataset {self.dataset} qubit {self.qubit_index} round {round + 1} of {n}: ' +
                 f'rotated I,Q shots for t1_ge at delay time: {np.round(delay_times[idx],2)} us')

        _, _ = plot_shots(i_new, q_new, states, rotated=True, title=title)

    def process_shots(self, I_shots, Q_shots, n, steps):
        return process_shots(I_shots, Q_shots, n, steps, 
                self.ana_params["theta"], 
                self.ana_params["threshold"], 
                thresholding=True if "thresholding" not in self.ana_params.keys() else self.ana_params["thresholding"],
                return_per_point_errs=False if "per_pt_errs" not in self.ana_params.keys() else self.ana_params["per_pt_errs"])

    def t1_fit(self, signal, delay_times, round, n, plot=False, save_fig=False,
            save_plt_dir="", iminuit_method = False, per_pt_errs = None):

        T1_est, T1_err, q1_fit_exponential = fit_t1(signal, delay_times, iminuit_fit_instead=iminuit_method, y_errs = per_pt_errs)

        title = (f'{self.dataset} Q{self.qubit_index + 1} round {round + 1} of {n}: ' +
                 f't1_ge = {T1_est:.2f} +/- {T1_err:.2f} us')

        if plot: plot_t1_simple(signal, delay_times, q1_fit_exponential, title=title, per_pt_errs = per_pt_errs)
        if save_fig: plot_t1_simple(signal, delay_times, q1_fit_exponential, title=title, per_pt_errs=per_pt_errs, save_fig=save_fig,
            save_plt_dir=save_plt_dir)

        return q1_fit_exponential, T1_err, T1_est


    def get_t1_in_round(self, delay_times, p_excited, n, round, p_errs = None, plot=True, save_fig=False,
            save_plt_dir="", iminuit_method = False, verbose = False):
        if verbose:
            if iminuit_method:
                print('Using iminuit for T1 exponential fitting. 3-parameter exponential model.')
            else:
                print('Using default curvefit for T1 exponential fitting. 4-parameter exponential model.')

        p_excited_in_round = p_excited[round][:]

        if p_errs is not None:
            p_errs_in_round = p_errs[round][:]
        else:
            p_errs_in_round = None

        q1_fit_exponential, T1_err, T1_est = self.t1_fit(p_excited_in_round, delay_times, round, n, plot=plot, save_fig=save_fig,
                                            save_plt_dir=save_plt_dir,iminuit_method=iminuit_method, per_pt_errs = p_errs_in_round)

        # if p_errs is not None and plot is True:
        #     # Check whether the per-point errors on the T1 curve behave like proper 1-sigma uncertainties
        #     check_per_point_errs(p_excited_in_round, p_errs_in_round, q1_fit_exponential, plot = plot, verbose=verbose)

        return q1_fit_exponential, T1_err, T1_est

    def get_all_t1(self, delay_times, p_excited, n, plot_idxs=[], p_errs = None, iminuit_method = False, verbose = False):

        t1s = np.zeros(n) #[]
        t1_errs = np.zeros(n) #[]

        for round in np.arange(n):
            _, t1_errs[round], t1s[round] = self.get_t1_in_round(delay_times, p_excited, n, round, p_errs = p_errs, plot=(round in plot_idxs),
                                                                 iminuit_method = iminuit_method, verbose = verbose)

        return t1s.tolist(), t1_errs.tolist()


def t1_demo(data_dir, dataset='2025-04-15_21-24-46', QubitIndex=0, threshold=-1285.08904, theta=0.17681, selected_round=[10, 73]):
    
    ana_params = {
        "theta": theta,
        "threshold": threshold,
        "thresholding": True
    }

    t1_ge = AnaT1(data_dir, dataset, QubitIndex, ana_params=ana_params)
    data = t1_ge.load_all(verbose=True)
    result = t1_ge.run_analysis(verbose=True)
    t1_ge.cleanup()
    del t1_ge
    return data["dates"], result["t1s"], result["t1_errs"]