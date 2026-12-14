"""
AnaQSpec.py

This processes standard spectroscopy sweeps to find your target qubit transition frequency. It does this whether it's 1D or 2D data.

Dependencies:
    - AnalysisClass, datahandling, datetime, fit_tools, numpy, os, plotting

Usage:
    Import the module and use the functions such as AnaQSpec, qspec_demo, load_all, run_analysis, get_round and others as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os, datetime
import numpy as np

## QICKLAB methods
from ..datahandling.datafile_tools import find_h5_files, load_h5_data, get_data_field
from .fit_tools.fit_tools import fit_lorentzian
from .plotting.qspec_plotting import plot_qspec_simple
from .AnalysisClass import AnalysisClass

class AnaQSpec(AnalysisClass):

    expt_name = "qspec_ge"
    datagroup = 'QSpec'
    folder = "study_data"

    required_ana_keys = []
    optional_ana_keys = ["plot_idxs"]

    def load_all(self, verbose=False):
        ## Create a container for the output
        analysis_data = {}

        ## Find all the H5 files for this dataset
        ## N.B., this qubit index thing is a hack to make everything work between the two formats
        ## of data, hopefully we can rectify this in the future (>TODO<)
        h5_files, data_path, n = find_h5_files(self.data_dir, self.dataset, self.expt_name, 
            qubit_index=self.qubit_index,
            folder=self.folder)

        if len(h5_files) == 0:
            raise ValueError(f"No QSpec files for Q{self.qubit_index + 1} in {self.dataset}")

        dates = []
        I = []
        Q = []

        ## For each file in the dataset, load the data, pull specific data fields,
        ## and save it to the output dictonary.
        for i,h5_file in enumerate(h5_files):

            ## Load the selected H5 data into a dictionary, pull the frequency info from the first one
            load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup, save_r=1)
            if i==0:
                qspec_probe_freqs = get_data_field(load_data, self.datagroup, self.qubit_index, 'Frequencies')

            ## For every file add its I and Q
            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
            dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))
            I.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'I'))
            Q.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Q'))

            # dates.append(datetime.datetime.fromtimestamp(load_data[self.datagroup][self.qubit_index].get('Dates', [])[0][0]))

        ## Save the necessary data to the dictionary
        analysis_data["dates"] = dates
        analysis_data["n"] = n
        analysis_data["probe_freqs"] = qspec_probe_freqs
        analysis_data["I"] = I
        analysis_data["Q"] = Q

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

        qspec_freqs, qspec_errs, qspec_fwhms = self.get_all_qspec_freq(
            self.analysis_data["probe_freqs"] , 
            self.analysis_data["I"] , 
            self.analysis_data["Q"] , 
            self.analysis_data["n"] , 
            plot_idxs=[] if "plot_idxs" not in self.ana_params.keys() else self.ana_params["plot_idxs"], 
            )

        analysis_result["freqs"] = qspec_freqs
        analysis_result["errs"]  = qspec_errs
        analysis_result["fwhms"] = qspec_fwhms

        ## Save the output dictionary to the class instance and then return it
        self.analysis_result = analysis_result
        return analysis_result

    def get_round(self, rnd, plot=False):
        return self.get_qspec_freq_in_round( 
            self.analysis_data["probe_freqs"], 
            self.analysis_data["I"], 
            self.analysis_data["Q"], 
            rnd, 
            self.analysis_data["n"], 
            plot=plot)

    def fit_qspec(self, I, Q, freqs):
        mag = np.sqrt(np.square(I) + np.square(Q))
        freqs = np.array(freqs)
        freq_q = freqs[np.argmax(mag)]
        qfreq, qfreq_err, fwhm, qspec_fit, qspec_fit_amp = fit_lorentzian(mag, freqs, freq_q)
        return qfreq, qfreq_err, fwhm, qspec_fit

    def get_qspec_freq_in_round(self, qspec_probe_freqs, I, Q, round, n, plot=False):
        thisI = I[round]
        thisQ = Q[round]

        qfreq, qfreq_err, fwhm, qspec_fit = self.fit_qspec(thisI, thisQ, qspec_probe_freqs)

        if plot:

            title = (f'dataset {self.dataset} qubit {self.qubit_index} round {round + 1} of {n}: ' +
                     f'rotated I,Q shots for t1_ge')# at delay time: {np.round(delay_times[round],2)} us')

            _, _ = plot_qspec_simple(qspec_probe_freqs, thisI, thisQ, fitcurve=qspec_fit, title=title)

        return qfreq, qfreq_err, fwhm, qspec_fit

    def get_all_qspec_freq(self, qspec_probe_freqs, I, Q, n, plot_idxs=[]):
        qspec_freqs = np.zeros(n) #[]
        qspec_errs = np.zeros(n) #[]
        fwhms = np.zeros(n) #[]

        for round in np.arange(n):
            qfreq, qfreq_err, fwhm, _ = self.get_qspec_freq_in_round(qspec_probe_freqs, I, Q, round, n, plot=(round in plot_idxs))
            qspec_freqs[round] = qfreq
            qspec_errs[round] = qfreq_err
            fwhms[round] = fwhm

        return qspec_freqs.tolist(), qspec_errs.tolist(), fwhms.tolist()

def qspec_demo(data_dir, dataset='2025-04-15_21-24-46', QubitIndex=0, selected_round=[10, 73]):

    ana_params = {
        "plot_idxs": selected_round,
    }

    qspec_ge = AnaQSpec(data_dir, dataset, QubitIndex, ana_params=ana_params)
    data = qspec_ge.load_all()
    result = qspec_ge.run_analysis(verbose=True)
    qspec_ge.cleanup()
    del qspec_ge
    return data["dates"], result["freqs"]
