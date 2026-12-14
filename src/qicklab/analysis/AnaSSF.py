"""
AnaSSF.py

This processes single-shot readout data to give fidelity numbers.

Dependencies:
    - AnalysisClass, datahandling, datetime, fit_tools, numpy, os, utils

Usage:
    Import the module and use the functions such as AnaSSF, ssf_demo, load_all, run_analysis, get_round and others as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os, datetime
import numpy as np

## QICKLAB methods
from ..datahandling.datafile_tools import find_h5_files, load_h5_data, get_data_field
from .analysis_tools.shot_tools  import rotate_and_threshold
from .fit_tools.fit_tools import ssf_fit_two_gaussians_midpoint
from .AnalysisClass import AnalysisClass

class AnaSSF(AnalysisClass):

    expt_name = "ss_ge"
    datagroup = 'SS'
    folder = "study_data"
    
    required_ana_keys = []
    optional_ana_keys = ["method", "numbins"]

    def load_all(self, verbose=False):
        ## Create a container for the output
        analysis_data = {}

        ## Find all the H5 files for this dataset
        h5_files, data_path, n = find_h5_files(self.data_dir, self.dataset, self.expt_name, 
            qubit_index=self.qubit_index,
            folder=self.folder)

        if len(h5_files) == 0:
            raise ValueError(f"No SSF files for Q{self.qubit_index + 1} in {self.dataset}")

        dates = []
        I_g = []
        Q_g = []
        I_e = []
        Q_e = []

        ## For each file in the dataset, load the data, pull specific data fields,
        ## and save it to the output dictonary.
        for h5_file in h5_files:

            ## Load the selected H5 data into a dictionary, pull the frequency info from the first one
            load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup, save_r=1)

            ## For every file add its I and Q
            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
            dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))
            I_g.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'I_g'))
            Q_g.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Q_g'))
            I_e.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'I_e'))
            Q_e.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Q_e'))


        if verbose:
            print("Ig(shape):", np.shape(I_g), ";", "Qg(shape):", np.shape(Q_g))
            print("Ie(shape):", np.shape(I_e), ";", "Qe(shape):", np.shape(Q_e))
            print("n:",n)

        ## Save the necessary data to the dictionary
        analysis_data["dates"] = dates
        analysis_data["n"] = n
        analysis_data["I_g"] = I_g
        analysis_data["Q_g"] = Q_g
        analysis_data["I_e"] = I_e
        analysis_data["Q_e"] = Q_e

        # save the full H5 paths so the aggregator can copy them out to be used for analysis/debugging
        analysis_data["h5_files"] = [os.path.join(data_path, f) for f in h5_files]

        ## Save the output dictionary to the class instance and then return it
        self.analysis_data = analysis_data
        return analysis_data

    def run_analysis(self, verbose=False):
        ## Create a container for the output
        analysis_result = {}

        thetas, thresholds, fids, ig_new_data, ie_new_data = self.get_all_ssf(
            self.analysis_data["I_g"],
            self.analysis_data["Q_g"],
            self.analysis_data["I_e"],
            self.analysis_data["Q_e"],
            self.analysis_data["n"],

            numbins = 100 if "numbins" not in self.ana_params.keys() else self.ana_params["numbins"],
            method = "max_contrast" if "method" not in self.ana_params.keys() else self.ana_params["method"],
            verbose = verbose,
        )

        if "numbins" in self.ana_params.keys():
            print('user-defined numbins passed in SSF analysis: ', self.ana_params["numbins"])

        analysis_result["thetas"] = thetas
        analysis_result["thresholds"] = thresholds
        analysis_result["fids"] = fids
        analysis_result["ig_new_data"] = ig_new_data
        analysis_result["ie_new_data"] = ie_new_data
        
        ## Save the output dictionary to the class instance and then return it
        self.analysis_result = analysis_result
        return analysis_result

    def get_round(self, rnd, verbose=False):
        return self.get_ssf_in_round( 
            self.analysis_data["I_g"], 
            self.analysis_data["Q_g"], 
            self.analysis_data["I_e"], 
            self.analysis_data["Q_e"], 
            rnd,
            numbins = 100 if "numbins" not in self.ana_params.keys() else self.ana_params["numbins"],
            method = "max_contrast" if "method" not in self.ana_params.keys() else self.ana_params["method"],
            verbose = verbose,
        )

    def get_ssf_in_round(self, I_g, Q_g, I_e, Q_e, round, numbins=100, method="max_contrast", verbose=False):
        ok_methods = ["max_contrast", "gauss2"]
        if method not in ok_methods:
            raise Exception("ERROR: select valid thresholding method from: "+",".join(ok_methods))
        if verbose: print("Using method:",method,"for SSF analysis.")

        ig = np.array(I_g[round])
        qg = np.array(Q_g[round])
        ie = np.array(I_e[round])
        qe = np.array(Q_e[round])

        xg, yg = np.median(ig), np.median(qg)
        xe, ye = np.median(ie), np.median(qe)

        ## Compute the rotation angle
        ## note: this method of finding rotation angle is still sensitive to f-state population
        theta = -np.arctan2((ye - yg), (xe - xg))
        if verbose:
            print(f"centroid_g: {xg},{yg}")
            print(f"centroid_e: {xe},{ye}")

        ## Apply the rotation angle to the IQ data
        ig_new, qg_new, _ = rotate_and_threshold(ig, qg, theta, 0.0)
        ie_new, qe_new, _ = rotate_and_threshold(ie, qe, theta, 0.0)
        xlims = [np.min(ig_new), np.max(ie_new)]

        ## compute threshold and fid
        if method == "max_contrast":
            ## New means of each blob
            xg, yg = np.median(ig_new), np.median(qg_new)
            xe, ye = np.median(ie_new), np.median(qe_new)

            ng, binsg = np.histogram(ig_new, bins=numbins, range=xlims)
            ne, binse = np.histogram(ie_new, bins=numbins, range=xlims)

            ## compute fidelity using overlap of histograms
            contrast = np.abs(((np.cumsum(ng) - np.cumsum(ne)) / (0.5 * ng.sum() + 0.5 * ne.sum())))
            tind = contrast.argmax()
            threshold = binsg[tind]
            fid = contrast[tind]

        elif method == "gauss2":
            threshold, means, sigmas, weights, ground_idx, excited_idx = ssf_fit_two_gaussians_midpoint(ig_new, ie_new)

            # new means of each blob
            xg = means[ground_idx]
            xe = means[excited_idx]
            yg = np.median(qg_new[(ig_new < threshold)])
            ye = np.median(qe_new[(ie_new > threshold)])

            ## compute fidelity using overlap of histograms
            ## ideally we can replace with CDF, so there is no dependence on binning
            ng, binsg = np.histogram(ig_new, bins=numbins, range=xlims)
            ne, binse = np.histogram(ie_new, bins=numbins, range=xlims)
            contrast = np.abs(((np.cumsum(ng) - np.cumsum(ne)) / (0.5 * ng.sum() + 0.5 * ne.sum())))
            threshold_idx = (np.abs(binsg - threshold)).argmin()
            fid = contrast[threshold_idx]

        else: return None

        return theta, threshold, fid, ig_new, qg_new, ie_new, qe_new, xg, yg, xe, ye

    def get_all_ssf(self, I_g, Q_g, I_e, Q_e, n, numbins=100, method="max_contrast", verbose=False): 
        thetas = []
        thresholds = []
        fids = []
        ig_new_data = []
        ie_new_data = []

        for round in np.arange(n):
            theta, threshold, fid, ig_new, qg_new, ie_new, qe_new,_,_,_,_ = self.get_ssf_in_round(I_g, Q_g, I_e, Q_e, round,
                numbins = numbins, method = method, verbose = verbose)
            thetas.append(theta)
            thresholds.append(threshold)
            fids.append(fid)
            ig_new_data.append(ig_new)
            ie_new_data.append(ie_new)

        return thetas, thresholds, fids, ig_new_data, ie_new_data

def ssf_demo(data_dir, dataset='2025-04-15_21-24-46', QubitIndex=0, selected_round=[10, 73]):
    ssf_ge = AnaSSF(data_dir, dataset, QubitIndex)
    data = ssf_ge.load_all()
    result = ssf_ge.run_analysis()
    
    outdata = {}
    for rnd in selected_round:
        outdata[rnd] = ssf_ge.get_round(rnd)

    ssf_ge.cleanup()
    return outdata
