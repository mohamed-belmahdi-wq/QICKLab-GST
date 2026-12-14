"""
AnaStarkSpec.py

This script uses the AC Stark shift formula to estimate the number of photons in the cavity. It is used to calibrate readout power.

Dependencies:
    - AnalysisClass, analysis_specific_tools, datahandling, datetime, fit_tools, matplotlib, numpy, os, plotting, scipy, utils

Usage:
    Import the module and use the functions such as AnaStarkSpec, AnaStarkCalibration, starkspec_demo, load_all, run_analysis and others as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os, datetime
import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

## QICKLAB methods
from ..datahandling.datafile_tools import find_h5_files, load_h5_data, get_data_field
from .analysis_tools.shot_tools  import rotate_and_threshold, process_shots
from .plotting.stark_plotting import plot_stark_simple
from .fit_tools.stark_tools import gain2freq_Duffing
from .fit_tools.fit_tools import fit_lorentzian
from .fit_tools.fit_functions import duffing_oscillator_model
from .AnalysisClass import AnalysisClass

class AnaStarkSpec(AnalysisClass):

    expt_name = "starkspec_ge"
    datagroup = 'starkSpec'
    folder = "study_data"

    required_ana_keys = ["theta", "threshold", "anharmonicity", "duffing_constant"]
    optional_ana_keys = ["thresholding"]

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
        P = []

        ## For each file in the dataset, load the data, pull specific data fields,
        ## and save it to the output dictonary.
        for i,h5_file in enumerate(h5_files):

            ## Load the selected H5 data into a dictionary, pull the frequency info from the first one
            load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup, save_r=1)

            if i==0:
                gain_sweep = get_data_field(load_data, self.datagroup, self.qubit_index, 'Gain Sweep')
                steps = len(gain_sweep)
                reps = int(len(get_data_field(load_data, self.datagroup, self.qubit_index, 'I')) / steps)
                config = get_data_field(load_data, self.datagroup, self.qubit_index, 'Exp Config')


            ## For every file add its I, Q, and P
            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
            dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))
            I_shots.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'I', steps=steps, reps=reps, steps_first=True))
            Q_shots.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Q', steps=steps, reps=reps, steps_first=True))
            P.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'P'))

            # dates.append(datetime.datetime.fromtimestamp(load_data[self.datagroup][self.qubit_index].get('Dates', [])[0][0]))

        if verbose: 
            print("I(shape):", np.shape(I_shots), "Q(shape):", np.shape(Q_shots))
            print("# Steps:", steps, "# Reps:", reps)

        ## Save the necessary data to the dictionary
        analysis_data["detuning"] = config["stark_shift_spec"]["detuning"][self.qubit_index]
        analysis_data["dates"] = dates
        analysis_data["n"] = n
        analysis_data["gain_sweep"] = gain_sweep
        analysis_data["steps"] = steps
        analysis_data["reps"] = reps
        analysis_data["I"] = I_shots
        analysis_data["Q"] = Q_shots
        analysis_data["P"] = P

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

        stark_p_excited = self.process_shots(
            self.analysis_data["I"] , 
            self.analysis_data["Q"] , 
            self.analysis_data["n"] , 
            self.analysis_data["steps"] , 
            )

        stark_p_excited_subtract = self.background_subtract(stark_p_excited)
        prominence = 6 * np.std(stark_p_excited_subtract)

        stark_freqs = self.gain2freq(self.analysis_data["gain_sweep"])

        TLS_freqs = self.find_TLS(stark_p_excited_subtract, prominence)

        analysis_result["p_excited"] = stark_p_excited
        analysis_result["p_excited_subtract"] = stark_p_excited_subtract
        analysis_result["freqs"]  = stark_freqs
        analysis_result["TLS_freqs"] = TLS_freqs

        ## Save the output dictionary to the class instance and then return it
        self.analysis_result = analysis_result
        return analysis_result

    def get_round(self, rnd, plot=False):
        return self.get_p_excited_in_round( 
            self.analysis_data["gain_sweep"], 
            self.analysis_result["p_excited"], 
            self.analysis_data["n"], 
            rnd, 
            plot=plot)

    def plot_shots(self, I_shots, Q_shots, gains, n, round=0, idx=10):
        this_I = I_shots[round][idx,:]
        this_Q = Q_shots[round][idx,:]

        i_new, q_new, states = rotate_and_threshold(this_I, this_Q, self.theta, self.threshold)

        title = (f'dataset {self.dataset} qubit {self.qubit_index} round {round + 1} of {n}: ' +
                 f'rotated I,Q shots for stark_spec at gain: {np.round(gains[idx],2)}')

        _, _ = plot_shots(i_new, q_new, states, rotated=True, title=title)

    def process_shots(self, I_shots, Q_shots, n, steps):
        return process_shots(I_shots, Q_shots, n, steps, 
            self.ana_params["theta"], 
            self.ana_params["threshold"], 
            thresholding=True if "thresholding" not in self.ana_params.keys() else self.ana_params["thresholding"], 
            axis=1)

    def gain2freq(self, gains):
        steps = int(len(gains)/2)
        gains_pos_detuning = gains[steps:] ## Second half of gains are positively detuned
        gains_neg_detuning = gains[:steps] ## First half of gains are negatively detuned

        freq_pos = gain2freq_Duffing(gains_pos_detuning, 
            self.ana_params["duffing_constant"],
            self.ana_params["anharmonicity"], 
            -1*self.analysis_data["detuning"])
        freq_neg = gain2freq_Duffing(gains_neg_detuning, 
            self.ana_params["duffing_constant"], 
            self.ana_params["anharmonicity"],    
            self.analysis_data["detuning"])

        freqs = np.concatenate( (freq_neg,freq_pos) )
        return freqs

    def get_p_excited_in_round(self, gains, p_excited, n, round, plot=True):
        p_excited_in_round = p_excited[round][:]

        title = (f'dataset {self.dataset} qubit {self.qubit_index + 1} round {round + 1} of {n}: ' + 
                  ' stark spectroscopy')
        if plot: _, _ = plot_stark_simple(gains, self.gain2freq(gains), p_excited_in_round, title=title)

        return p_excited_in_round

    def background_subtract(self, p_excited):
        ## subtract background based on median value of positive and negative detuning

        [n, g] = np.shape(p_excited)

        ## split array to correspond to gain sweep averaged over for each detuning
        slices = np.split(np.array(p_excited), [int(g/2)], axis=1)

        slice0 = slices[0]
        medians0 = np.median(slice0, axis=1)
        slice_subtract0 = slice0 - np.transpose(np.tile(medians0, (int(g/2),1)))

        slice1 = slices[1]
        medians1 = np.median(slice1, axis=1)
        slice_subtract1 = slice1 - np.transpose(np.tile(medians1, (int(g/2),1)))

        p_excited_subtract = np.concatenate((slice_subtract0, slice_subtract1),axis=1)

        return p_excited_subtract

    def find_TLS_in_round(self, p_excited_in_round, prominence):
        ## use scipy peak finding to identify dips in P(e)

        [peaks, properties] = find_peaks(-1*np.array(p_excited_in_round), prominence=prominence)

        return peaks, properties

    def find_TLS(self, p_excited, prominence):
        list_of_peaks = []
        for p_excited_in_round in p_excited:
            peaks, properties = self.find_TLS_in_round(p_excited_in_round, prominence)
            list_of_peaks.append(peaks)

        return list_of_peaks

class AnaStarkCalibration(AnalysisClass):
    expt_name = "starkshift2D"
    datagroup = 'stark2D'
    folder = "study_data"

    required_ana_keys = ["anharmonicity"]
    optional_ana_keys = []

    def load_all(self, verbose=False):
        ## Create a container for the output
        analysis_data = {}

        ## Find all the H5 files for this dataset
        h5_files, data_path, n = find_h5_files(self.data_dir, self.dataset, self.expt_name,
                                               qubit_index=self.qubit_index if self.folder == "optimization" else None,
                                               folder=self.folder)

        dates = []
        I = []
        Q = []

        ## For each file in the dataset, load the data, pull specific data fields,
        ## and save it to the output dictonary.
        for i, h5_file in enumerate(h5_files):

            ## Load the selected H5 data into a dictionary, pull the frequency info from the first one
            load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup, save_r=1)

            if i == 0:
                gain_sweep = get_data_field(load_data, self.datagroup, self.qubit_index, 'Res Gain Sweep')
                freq_sweep = get_data_field(load_data, self.datagroup, self.qubit_index, 'Qu Frequency Sweep')
                gain_steps = len(gain_sweep)
                freq_steps = len(freq_sweep)
                config = get_data_field(load_data, self.datagroup, self.qubit_index, 'Exp Config')

            ## For every file add its I, Q, and P
            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
            dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))
            I.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'I', steps=gain_steps, reps=freq_steps,
                                          steps_first=True))
            Q.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Q', steps=gain_steps, reps=freq_steps,
                                          steps_first=True))

            # dates.append(datetime.datetime.fromtimestamp(load_data[self.datagroup][self.qubit_index].get('Dates', [])[0][0]))

        if verbose:
            print("I(shape):", np.shape(I_shots), "Q(shape):", np.shape(Q_shots))
            print("# Steps:", steps, "# Reps:", reps)

        ## Save the necessary data to the dictionary
        #analysis_data["detuning"] = config["stark_shift_2D"]["detuning"][self.qubit_index]
        analysis_data["detuning"] = 20
        analysis_data["dates"] = dates
        analysis_data["n"] = n
        analysis_data["gain_sweep"] = gain_sweep
        analysis_data["freq_sweep"] = freq_sweep
        analysis_data["I"] = I[0]
        analysis_data["Q"] = Q[0]

        ## Save the output dictionary to the class instance and then return it
        self.analysis_data = analysis_data
        return analysis_data

    def run_analysis(self, verbose=False):
        ## Create a container for the output
        analysis_result = {}

        ## For each file in the dataset, use the information saved in self.analysis data to
        ## do something, and save it to the output dictonary.

        qfreq, qfreq_err, fwhm = self.find_stark_shift(self.analysis_data["freq_sweep"], self.analysis_data["gain_sweep"],self.analysis_data["I"], self.analysis_data["Q"])
        duffing_constant = self.fit_duffing_oscillator(self.analysis_data["gain_sweep"], qfreq, self.ana_params["anharmonicity"], self.analysis_data["detuning"])
        self.plot_stark_calibration(self.analysis_data["freq_sweep"], self.analysis_data["gain_sweep"],self.analysis_data["I"], self.analysis_data["Q"], qfreq, qfreq_err, fwhm, duffing_constant)

        analysis_result["qfreq"] = qfreq
        analysis_result["qfreq_err"] = qfreq_err
        analysis_result["fwhm"] = fwhm

        ## Save the output dictionary to the class instance and then return it
        self.analysis_result = analysis_result
        return analysis_result


    def find_stark_shift(self, freq_sweep, gain_sweep, I, Q):
        ### fit a Lorentzian at each stark tone gain to find the stark shifted qubit frequency
        magnitude = np.sqrt(np.square(I) + np.square(Q))
        qfreq = np.zeros_like(gain_sweep)
        qfreq_err = np.zeros_like(gain_sweep)
        fwhm = np.zeros_like(gain_sweep)

        for g,gain in enumerate(gain_sweep):
            this_magnitude = magnitude[g]
            #freq_q = freq_sweep[np.argmax(magnitude[0])]
            freq_q = 4190
            qfreq[g], qfreq_err[g], fwhm[g], fit, fit_amp = fit_lorentzian(this_magnitude, freq_sweep, freq_q)

        return qfreq, qfreq_err, fwhm

    def plot_stark_calibration(self, freq_sweep, gain_sweep, I, Q, qfreq, qfreq_err, fwhm, duffing_constant):
        magnitude = np.sqrt(np.square(I) + np.square(Q))

        fig, axes = plt.subplots(3,1)

        ax = axes[0]
        ax.pcolormesh(freq_sweep, gain_sweep, magnitude)
        ax.set_xlabel("Probe Frequency [MHz]")
        ax.set_ylabel("Stark Tone Gain [a.u.]")
        ax.scatter(qfreq, gain_sweep,color='r')

        ax = axes[1]
        ax.errorbar(gain_sweep, qfreq, qfreq_err)
        ax.set_xlabel("Stark Tone Gain [a.u.]")
        ax.set_ylabel("Stark Shifted Qubit Frequency [MHz]")
        ax.plot(gain_sweep, duffing_oscillator_model(duffing_constant, self.ana_params["anharmonicity"], gain_sweep, self.analysis_data["detuning"]))

        ax = axes[2]
        ax.plot(gain_sweep, fwhm)
        ax.set_xlabel("Stark Tone Gain [a.u.]")
        ax.set_ylabel("FWHM of Stark Shifted Qubit Frequency [MHz]")

        plt.show()

    def fit_duffing_oscillator(self, gain_sweep, qfreq, anharmonicity, detuning):

        params, covariance = curve_fit(lambda gain_sweep, duffing_constant: duffing_oscillator_model(duffing_constant, anharmonicity, gain_sweep, detuning), gain_sweep, qfreq, p0=100)
        return params[0]


def starkspec_demo(data_dir, dataset='2025-04-15_21-24-46', QubitIndex=0, duffing_constant=220, threshold=-1285.08904, theta=0.17681, selected_round=[10, 73]):
    ana_params = {
        "theta": theta,
        "threshold": threshold,
        "anharmonicity": anharmonicity,
        "duffing_constant": duffing_constant,
        "thresholding": True,
    }

    stark = AnaStarkSpec(data_dir, dataset, QubitIndex, ana_params=ana_params)
    data = stark.load_all(verbose=True)
    result = stark.run_analysis(verbose=True)
    
    outdata = {}
    for rnd in selected_round:
        outdata[rnd] = stark.get_round(rnd, plot=True)
    return outdata

    stark.cleanup()
    del stark
    return data["dates"], data["n"], data["gain_sweep"], result["p_excited"], result["freqs"], outdata

