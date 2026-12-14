"""
AnaAmpRabi.py

This script finds your best pi-pulse driving amplitude. It takes your amplitude Rabi data, fits a sine curve to it, and outputs the optimal drive amplitude you should be using.

Dependencies:
    - AnalysisClass, analysis, datahandling, datetime, numpy, os

Usage:
    Import the module and use the functions such as AnaAmpRabi, amp_rabi_demo, load_all, run_analysis, get_round and others as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os, datetime
import numpy as np

from ..datahandling.datafile_tools import find_h5_files, load_h5_data, get_data_field
from ..analysis.fit_tools.fit_tools import fit_amp_rabi
from .AnalysisClass import AnalysisClass

class AnaAmpRabi(AnalysisClass):

    expt_name = "rabi_ge"
    datagroup = 'Rabi'
    folder = "optimization"
    
    required_ana_keys = []
    optional_ana_keys = []

    def load_all(self, verbose=False):
        ## Create a container for the output
        analysis_data = {}

        ## Find all the H5 files for this dataset
        h5_files, data_path, n = find_h5_files(self.data_dir, self.dataset, self.expt_name, 
            qubit_index=self.qubit_index,
            folder=self.folder)

        dates = []
        I = []
        Q = []

        ## For each file in the dataset, load the data, pull specific data fields,
        ## and save it to the output dictonary.
        for i,h5_file in enumerate(h5_files):

            ## Load the selected H5 data into a dictionary, pull the frequency info from the first one
            load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup, save_r=1)

            if i==0:
                gains = get_data_field(load_data, self.datagroup, self.qubit_index, 'Gains')

            ## For every file add its I, Q
            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
            dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))
            I.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'I'))
            Q.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Q'))

        if verbose: 
            print("I(shape):", np.shape(I), "Q(shape):", np.shape(Q))

        ## Save the necessary data to the dictionary
        analysis_data["dates"] = dates
        analysis_data["n"] = n
        analysis_data["gains"] = gains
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

        pi_amps = self.get_all_pi_amp(
            self.analysis_data["gains"] , 
            self.analysis_data["I"] , 
            self.analysis_data["Q"] , 
            self.analysis_data["n"] ,
            )

        analysis_result["pi_amps"] = pi_amps

        ## Save the output dictionary to the class instance and then return it
        self.analysis_result = analysis_result
        return analysis_result

    def get_round(self, rnd, plot=False):
        return self.get_pi_amp_in_round( 
            self.analysis_data["gains"] , 
            self.analysis_data["I"] , 
            self.analysis_data["Q"] , 
            rnd)

    def get_pi_amp_in_round(self, gains, I, Q, round):
        signal = 'None'
        mag = np.sqrt(np.square(I[round] + np.square(Q[round])))
        pi_amp, cosine_fit, _, _, _, _, _  = fit_amp_rabi(signal, I[round], Q[round], mag, gains)
        return pi_amp, cosine_fit, mag

    def get_all_pi_amp(self, gains, I, Q, n):
        pi_amps = []
        for round in np.arange(n):
            pi_amp, cosine_fit, mag = self.get_pi_amp_in_round(gains, I, Q, round)
            pi_amps.append(pi_amp)

        return pi_amps

def amp_rabi_demo(data_dir, dataset='2025-04-15_21-24-46', QubitIndex=0, selected_round=[10, 73]):
    amp_rabi = AnaAmpRabi(data_dir, dataset, QubitIndex)
    data = amp_rabi.load_all()
    result = amp_rabi.run_analysis()
    
    outdata = {}
    for rnd in selected_round:
        outdata[rnd] = amp_rabi.get_round(rnd)

    amp_rabi.cleanup()
    return result, outdata

