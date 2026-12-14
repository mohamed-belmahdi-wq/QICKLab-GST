"""
AnaResTimestream.py

This records the resonator's response over long periods of time. Use it to monitor for slowly drifting signatures in the system.

Dependencies:
    - AnalysisClass, datahandling, datetime, lmfit, matplotlib, numpy, os, scipy

Usage:
    Import the module and use the functions such as AnaResTimestream, load_all as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os, datetime
import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
import lmfit
from lmfit import Minimizer
import matplotlib.pyplot as plt
from matplotlib import gridspec

from ..datahandling.datafile_tools import find_h5_files, load_h5_data, process_h5_data, get_data_field
from .AnalysisClass import AnalysisClass


class AnaResTimestream(AnalysisClass):
    expt_name = "timestream_jcrun7"
    datagroup = "timestream_jcrun7"
    folder = "study_data"

    required_ana_keys = []
    optional_ana_keys = []

    def load_all(self, verbose=False):
        ## Create a container for the output
        analysis_data = {}

        ## Find all the H5 files for this dataset
        h5_files, data_path, n = find_h5_files(self.data_dir, self.dataset, self.expt_name,
                                               qubit_index=self.qubit_index if self.folder == "optimization" else None,
                                               folder=self.folder)

        dates = []
        counts = []

        ## For each file in the dataset, load the data, pull specific data fields,
        ## and save it to the output dictionary
        #h5_files = h5_files[90:122]
        for i, h5_file in enumerate(h5_files):

            ## Load the selected H5 data into a dictionary, pull the frequency info from the first one
            load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup, save_r=1)

            ## For every file add its data
            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
            dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))

            this_counts = get_data_field(load_data, self.datagroup, self.qubit_index, 'counts')

            if i == 0:
                bin_edges = get_data_field(load_data, self.datagroup, self.qubit_index, 'bin_edges')
                freq = get_data_field(load_data, self.datagroup, self.qubit_index, 'freq')
                config = get_data_field(load_data, self.datagroup, self.qubit_index, "Syst Config")
                counts.append(this_counts)

            else:
                counts.append(this_counts - np.sum(counts,0)) ## histogram was summed over rounds, oops...this will fix it


        ## Save the necessary data to the dictionary
        analysis_data["dates"] = dates
        analysis_data["n"] = n
        analysis_data["bin_edges"] = bin_edges
        analysis_data["counts"] = counts
        analysis_data["frequency"] = freq
        analysis_data["config"] = config

        self.analysis_data = analysis_data
        return analysis_data