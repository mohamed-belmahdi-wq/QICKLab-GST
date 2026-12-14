"""
AnaAutoThreshold.py

This grabs a cloud of IQ single shot data and automatically finds the best lines to draw to separate the states. You can use this to figure out where g and e are in IQ space.

Dependencies:
    - AnalysisClass, datahandling, matplotlib, numpy, os, sklearn, utils

Usage:
    Import the module and use the functions such as AnaAutoThreshold, auto_threshold_demo, load_all, run_analysis, get_threshold_kmeans and others as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

## QICKLAB methods
from ..datahandling.datafile_tools import find_h5_files, load_h5_data, get_data_field
from .analysis_tools.shot_tools  import rotate_and_threshold
from .AnalysisClass import AnalysisClass

class AnaAutoThreshold(AnalysisClass):

    expt_name = "starkspec_ge"
    datagroup = 'starkSpec'
    folder = "study_data"

    required_ana_keys = []
    optional_ana_keys = ["method","idx","ssf_theta","ssf_angle","res_phase","ro_length","plot"]

    def load_all(self, verbose=False):
        #load in sample I,Q data

        ## Create a container for the output
        analysis_data = {}

       ## if there is another measurement for which raw I,Q shots are saved that we want to pull sample data from (e.g. T1, Fast Relaxation),
       ## we can add another if statement here. Only stark shift data implemented for now.

        if self.datagroup == "starkSpec":
            #load sample I,Q data from first round of stark spec

            ## Find all the H5 files for this dataset
            h5_files, data_path, n = find_h5_files(self.data_dir, self.dataset, self.expt_name,
            qubit_index=self.qubit_index,
            folder=self.folder)

            ## Determine which file we care about
            idx = 0 if "idx" not in self.ana_params.keys() else int(self.ana_params["idx"])
            if verbose: print("Using H5 file with index:",idx)

            ## Load the selected H5 data into a dictionary
            load_data = load_h5_data(os.path.join(data_path, h5_files[idx]), self.datagroup, save_r=1)

            ## Pull the gain sweep info and determine how many steps there are
            gain_sweep = get_data_field(load_data, self.datagroup, self.qubit_index, 'Gain Sweep')
            steps = len(gain_sweep) ; del gain_sweep
        
            step_idx = 0 if "step_idx" not in self.ana_params.keys() else int(self.ana_params["step_idx"])
            if verbose: print("Retrieving data from step:",step_idx)

            ## Load the I and Q data
            I_shots = get_data_field(load_data, self.datagroup, self.qubit_index, 'I')
            Q_shots = get_data_field(load_data, self.datagroup, self.qubit_index, 'Q')
            reps = int(len(I_shots) / steps)

            I_shots = I_shots.reshape([steps, reps])
            Q_shots = Q_shots.reshape([steps, reps])

            ## Save the necessary data to the dictionary
            analysis_data["sample_I"] = I_shots[step_idx]
            analysis_data["sample_Q"] = Q_shots[step_idx]

        elif self.datagroup == "T1":
            # load sample I,Q data from first round of T1

            ## Find all the H5 files for this dataset
            h5_files, data_path, n = find_h5_files(self.data_dir, self.dataset, self.expt_name,
                                                   qubit_index=self.qubit_index,
                                                   folder=self.folder)

            ## Determine which file we care about
            idx = 0 if "idx" not in self.ana_params.keys() else int(self.ana_params["idx"])
            if verbose: print("Using H5 file with index:", idx)

            ## Load the selected H5 data into a dictionary
            load_data = load_h5_data(os.path.join(data_path, h5_files[idx]), self.datagroup, save_r=1)

            ## Pull the delay times info and determine how many steps there are
            delay_times = get_data_field(load_data, self.datagroup, self.qubit_index, 'Delay Times')
            steps = len(delay_times)
            del delay_times

            step_idx = 0 if "step_idx" not in self.ana_params.keys() else int(self.ana_params["step_idx"])
            if verbose: print("Retrieving data from step:", step_idx)

            ## Load the I and Q data
            I_shots = get_data_field(load_data, self.datagroup, self.qubit_index, 'Ishots')
            Q_shots = get_data_field(load_data, self.datagroup, self.qubit_index, 'Qshots')
            reps = int(len(I_shots) / steps)

            I_shots = I_shots.reshape([steps, reps])
            Q_shots = Q_shots.reshape([steps, reps])

            ## Save the necessary data to the dictionary
            analysis_data["sample_I"] = I_shots[step_idx]
            analysis_data["sample_Q"] = Q_shots[step_idx]

        else: # Kmeans is an alternative if you don't have ssf data
            if self.ana_params["method"] == "kmeans":
                print("ERROR: must provide sample I,Q data for kmeans thresholding method")
                return
            analysis_data["sample_I"] = None
            analysis_data["sample_Q"] = None
            if verbose:
                print(f"No data sampling set up for data group {self.datagroup}")

        ## Save the output dictionary to the class instance and then return it
        self.analysis_data = analysis_data
        return analysis_data

    def run_analysis(self, verbose=False, plot=False):

        ## check for valid thresholding method
        ok_methods = ["kmeans", "from_ssf"]
        if self.ana_params["method"] not in ok_methods:
            raise Exception("ERROR: select valid thresholding method from: " + ",".join(ok_methods))
        if verbose: print("Using method:", self.ana_params["method"], "for auto_threshold analysis.")

        ## Create a container for the output
        analysis_result = {}

        ## For each file in the dataset, use the information saved in self.analysis data to
        ## do something, and save it to the output dictonary.

        if self.ana_params["method"] == "kmeans":
            theta, threshold, I_new, Q_new, state = self.get_threshold_kmeans(self.analysis_data["sample_I"], self.analysis_data["sample_Q"])

        if self.ana_params["method"] == "from_ssf":
            if self.ana_params["ssf_theta"] is None or self.ana_params["ssf_threshold"] is None or self.ana_params[
                "res_phase"] is None or self.ana_params["ro_length"] is None:
                raise Exception("ERROR: method from_ssf requires ssf theta, ssf threshold, res_phase, and ro_length")


            theta, threshold, I_new, Q_new, state = self.get_threshold_from_ssf(self.ana_params["ssf_theta"],
                                                                                self.ana_params["ssf_threshold"],
                                                                                self.ana_params["res_phase"],
                                                                                self.ana_params["ro_length"],
                                                                                self.analysis_data["sample_I"],
                                                                                self.analysis_data["sample_Q"],
                                                                                )

        if self.ana_params["plot"]:
            #check sample data exists
            if self.analysis_data["sample_I"] is not None:
                self.plot_threshold_on_sample_data(theta, threshold, self.analysis_data["sample_I"], self.analysis_data["sample_Q"], I_new, Q_new, state)
            else:
                raise Exception("ERROR: plot=True requires sample I,Q data")


        analysis_result["theta"] = theta
        analysis_result["threshold"] = threshold
        analysis_result["I_new"] = I_new
        analysis_result["Q_new"] = Q_new
        analysis_result["state"] = state

        if verbose: print("Threshold:", threshold, "\nTheta:", theta)

        ## Save the output dictionary to the class instance and then return it
        self.analysis_result = analysis_result
        return analysis_result

    def get_threshold_kmeans(self, I_shots, Q_shots):

        ## Setup and evaluate the clustering algorithm to find the unrotated centroids
        kmeans = KMeans(n_clusters=2).fit(np.transpose([I_shots, Q_shots]))
        ye = kmeans.cluster_centers_[1, 1]
        xe = kmeans.cluster_centers_[1, 0]
        yg = kmeans.cluster_centers_[0, 1]
        xg = kmeans.cluster_centers_[0, 0]

        ## Find and apply the rotation angle to project on the "i_new" direction
        theta = -np.arctan2((ye - yg), (xe - xg))
        xe_new, ye_new, _ = rotate_and_threshold(xe, ye, theta, 0.0)
        xg_new, yg_new , _ = rotate_and_threshold(xg, yg, theta, 0.0)

        # threshold is mean of rotated centroids
        threshold = np.mean([xg_new, xe_new])
        i_new, q_new, state = rotate_and_threshold(I_shots, Q_shots, theta, threshold)

        return theta, threshold, i_new, q_new, state

    def plot_threshold_on_sample_data(self, theta, threshold, I_shots, Q_shots, I_new, Q_new, state):
        fig, axes = plt.subplots(1,2, constrained_layout=True)

        ax = axes[0]
        ax.scatter(I_shots, Q_shots, c="k", s=10)
        ax.set_xlabel("I")
        ax.set_ylabel("Q")
        ax.set_title("raw I,Q sample data")
        ax.set_aspect("equal")

        ax = axes[1]
        ax.scatter(I_new[state == 0], Q_new[state == 0], c="b", label="g", s=10)
        ax.scatter(I_new[state == 1], Q_new[state == 1], c="r", label="e", s=10)
        ax.legend()
        ax.plot([threshold, threshold], [np.min(Q_new), np.max(Q_new)], ":k", linewidth=3)
        ax.set_xlabel("I'")
        ax.set_ylabel("Q'")
        ax.set_title("rotate and threshold I,Q sample data")
        ax.set_aspect("equal")


        fig.suptitle(f"theta = {np.round(theta,2)}, threshold = {np.round(threshold,2)}")


    def get_threshold_from_ssf(self, ssf_theta, ssf_threshold, res_phase, ro_length, I_shots, Q_shots):

        # un-normalize the threshold
        # to do: incorporate dc offset here and for T1 shots processing
        threshold = (ssf_threshold) * ro_length # do we not add back any offset of this readout channel? like -0.5
        print('ro_length passed: ', ro_length)
        # find theta for raw I,Q space

        # theta = 2 * ssf_theta - res_phase # Arianna asks: why was this being done before? multiplying by two
        # 2 comes from double rotation in run 6 science run, can ignore here for run 8.
        theta = ssf_theta - res_phase

        ## if sample data is provided, rotate and threshold
        if I_shots is not None:
            I_new, Q_new, state = rotate_and_threshold(I_shots, Q_shots, theta, threshold)

            return theta, threshold, I_new, Q_new, state
        else:
            return None, None, None, None, None


def auto_threshold_demo(data_dir, dataset='2025-04-15_21-24-46', QubitIndex=0, verbose=True, res_phase=1.748, ro_length=211):

    ana_params = {
        "idx": 0,
        "plot": True,
        "method": "kmeans",
        "ssf_theta": None,
        "ssf_threshold": None,
        "res_phase": res_phase,
        "ro_length": ro_length,
    }

    # if ana_params["method"] == "from_ssf":
    #     ## load ssf data from optimization. Pass data and result to the AnaAutoThreshold class
    #     print("Loading optimization SSF data...")
    #
    #     ssf_ana_params = {
    #         "method": "gauss2",
    #     }
    #
    #     opt_ssf_ge = AnaSSF(data_dir, dataset, QubitIndex, folder="optimization", ana_params=ssf_ana_params)
    #     ssf_data = opt_ssf_ge.load_all(verbose=verbose)
    #     ssf_result = opt_ssf_ge.run_analysis(verbose=verbose)
    #     ana_params["ssf_theta"] = ssf_result["thetas"][0]
    #     ana_params["ssf_threshold"] = ssf_result["thresholds"][0]

    auto = AnaAutoThreshold(data_dir, dataset, QubitIndex, ana_params=ana_params)

    data = auto.load_all()
    result = auto.run_analysis(verbose=verbose)

    auto.cleanup()
    del auto
    return result
