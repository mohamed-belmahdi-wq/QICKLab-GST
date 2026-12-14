"""
AnalysisClass.py

This is the core template script that other analysis classes are built upon. It ensures that analysis methods have a consistent structure.

Dependencies:
    - datahandling, numpy, os

Usage:
    Import the module and use the functions such as AnalysisClass, load_all, run_analysis, get_round, cleanup as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os
import numpy as np

from ..datahandling.datafile_tools import find_h5_files, load_h5_data, get_data_field


class AnalysisClass:

    expt_name = "test"
    datagroup = 'QSpec'
    folder = "study_data"

    required_ana_keys = []
    optional_ana_keys = []

    def __init__(self, data_dir, dataset, qubit_index, folder=None, expt_name=None, datagroup=None, ana_params={}):
        
        ## Save the arguments to the class
        self.data_dir = data_dir
        self.dataset = dataset
        self.datagroup = datagroup if datagroup is not None else self.datagroup
        self.qubit_index = qubit_index
        self.expt_name = expt_name if expt_name is not None else self.expt_name
        self.folder = folder if folder is not None else self.folder

        ## Check the analysis params keys against the required keys
        for req_key in self.required_ana_keys:
            if req_key not in ana_params.keys(): 
                raise KeyError("ERROR: required keys not found in ana_params: "+",".join(self.required_ana_keys))
        self.ana_params = ana_params


    def load_all(self, verbose=False):
        ## Create a container for the output
        analysis_data = {}

        ## Find all the H5 files for this dataset
        h5_files, data_path, n = find_h5_files(self.data_dir, self.dataset, self.expt_name, 
            qubit_index=self.qubit_index,
            folder=self.folder)

        ## For each file in the dataset, load the data, pull specific data fields,
        ## and save it to the output dictonary.
        for i,h5_file in enumerate(h5_files):
            load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup)
            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
            
            ## Save a data dictionary to the output dictionary, one key for each piece of data
            ## that will be needed later to perform the analysis
            analysis_data[h5_file] = {
                "timestamps": timestamps,
            }

        ## Save the output dictionary to the class instance and then return it
        self.analysis_data = analysis_data
        return analysis_data


    def run_analysis(self, verbose=False):
        ## Create a container for the output
        analysis_result = {}

        ## For each file in the dataset, use the information saved in self.analysis data to
        ## do something, and save it to the output dictonary.
        for k in self.analysis_data.keys():

            analysis_result[k] = {
                "result":self.analysis_data[k]["timestamps"][0],
            }

        ## Save the output dictionary to the class instance and then return it
        self.analysis_result = analysis_result
        return analysis_result


    def get_round(self, rnd, plot=False):
        return None


    def cleanup(self, clear_results=False):
        del self.analysis_data
        if clear_results: del self.analysis_result

