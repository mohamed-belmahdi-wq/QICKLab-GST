"""
AnaRabiPopMeas.py

This tracks how state populations change during long, continuous sequences of Rabi pulses. It allows you to see how effective temp changes over time.

Dependencies:
    - AnalysisClass, analysis, datahandling, datetime, numpy, os

Usage:
    Import the module and use the functions such as AnaRabiPopMeas, rabipopmeas_demo, load_all, run_analysis, get_rpm_data_in_round and others as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os, datetime
import numpy as np
from ..analysis.plotting.rabi_plotting import plot_rabi
from ..analysis.fit_tools.fit_tools import fit_amp_rabi
from ..datahandling.datafile_tools import find_h5_files, load_h5_data, process_h5_data, get_data_field
from .AnalysisClass import AnalysisClass

class AnaRabiPopMeas(AnalysisClass):
    expt_name = "power_rabi_ef"
    datagroup = 'RabiPopMeas'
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
        qspec_ge_freqs = []
        I_Pe = []
        Q_Pe = []
        I_Pg = []
        Q_Pg = []
        Gains_Pe = []
        Gains_Pg = []

        ## For each file in the dataset, load the data, pull specific data fields,
        ## and save it to the output dictonary.
        for i, h5_file in enumerate(h5_files):

            ## Load the selected H5 data into a dictionary, pull the frequency info from the first one
            load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup, save_r=1)

            ## For every file add its data
            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
            dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))

            qspec_ge_freqs.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Qfreq_ge'))
            I_Pe.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'I1'))
            Q_Pe.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Q1'))
            I_Pg.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'I2'))
            Q_Pg.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Q2'))
            Gains_Pe.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Gains1'))
            Gains_Pg.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Gains2'))


        ## Save the necessary data to the dictionary
        analysis_data["dates"] = dates
        analysis_data["n"] = n
        analysis_data["qspec_ge_freqs"] = qspec_ge_freqs
        analysis_data["I_Pe"] = I_Pe
        analysis_data["Q_Pe"] = Q_Pe
        analysis_data["I_Pg"] = I_Pg
        analysis_data["Q_Pg"] = Q_Pg
        analysis_data["Gains_Pe"] = Gains_Pe
        analysis_data["Gains_Pg"] = Gains_Pg

        # save the full H5 paths so the aggregator can copy them out to be used for analysis/debugging
        analysis_data["h5_files"] = [os.path.join(data_path, f) for f in h5_files]

        ## Save the output dictionary to the class instance and then return it
        self.analysis_data = analysis_data
        return analysis_data

    def run_analysis(self, verbose=False, plot=None, outerFolder=None):
        """
        For each round, fit Pe and Pg Rabi traces (using fit_one_rpm/get_rpm_data_in_round),
        optionally plot, and return a compact result dict.

        """
        # Pull what load_all() stashed
        data = self.analysis_data
        n = data["n"]
        dates = data["dates"]
        I_Pe = data["I_Pe"]
        Q_Pe = data["Q_Pe"]
        Gains_Pe = data["Gains_Pe"]
        I_Pg = data["I_Pg"]
        Q_Pg = data["Q_Pg"]
        Gains_Pg = data["Gains_Pg"]
        qspec_ge_freqs = data["qspec_ge_freqs"]

        # Optional; default from ana_params if not explicitly passed.
        if plot is None:
            plot = bool(self.ana_params.get("plot", False))
        if outerFolder is None:
            outerFolder = self.ana_params.get("outerFolder", None)

        fit_results_per_round = []
        skipped_rounds = []
        cfg = None
        for rnd in range(n):
            try:
                res = self.get_rpm_data_in_round(dates, I_Pe, Q_Pe, Gains_Pe, I_Pg, Q_Pg, Gains_Pg,
                                                n, rnd, cfg, outerFolder, plot=plot)
            except Exception as e:
                if verbose:
                    print(f"[skipping] round {rnd + 1}/{n}: {e}")
                skipped_rounds.append(rnd)
                continue
            fit_results_per_round.append(res)

        # map successful rounds -> their qspec values if available
        qspec_ge_freqs_valid = [qspec_ge_freqs[i] for i in range(n) if i not in skipped_rounds]

        # map successful rounds -> their H5 files
        h5_all = self.analysis_data.get("h5_files", [])
        valid_idxs = [i for i in range(n) if i not in skipped_rounds]
        h5_files_valid = [h5_all[i] for i in valid_idxs] #these are the full paths to the h5 files

        # build outputs only from successful rounds
        analysis_result = {
            "fit_results_per_round": fit_results_per_round,
            "qspec_ge_freqs_valid": qspec_ge_freqs_valid,
            "dates_valid": [d["date"] for d in fit_results_per_round],
            "A_amp_Pe": [d.get("A_amp_Pe") for d in fit_results_per_round],
            "A_amp_Pg": [d.get("A_amp_Pg") for d in fit_results_per_round],
            "A_amp_err_Pe": [d.get("A_amp_err_Pe") for d in fit_results_per_round],
            "A_amp_err_Pg": [d.get("A_amp_err_Pg") for d in fit_results_per_round],
            "h5_paths_valid": h5_files_valid,
            "h5_filenames_valid": [os.path.basename(p) for p in h5_files_valid],
            "skipped_rounds": skipped_rounds}

        self.analysis_result = analysis_result
        return analysis_result

    def get_rpm_data_in_round(self, dates, I_Pe, Q_Pe, Gains_Pe, I_Pg, Q_Pg, Gains_Pg, n, round, config, outerFolder, plot=True):
        """Fit Pe and Pg traces for one round via fit_one_rpm; plot fits only when they exist; return merged dict."""
        if not (0 <= round < n):
            raise IndexError(f"round {round} out of bounds for n={n}")

        # Fit both population traces
        pe = self.fit_one_rpm(I_Pe[round], Q_Pe[round], Gains_Pe[round], round=round, pop='Pe')
        pg = self.fit_one_rpm(I_Pg[round], Q_Pg[round], Gains_Pg[round], round=round, pop='Pg')

        # Merge results
        rpm_fit_results_PePg = {"date": dates[round], "round": round + 1, **pe, **pg}

        # Fit overlays require ALL of these to be present
        pe_has_fit = all(pe.get(k) is not None for k in ("fit_I_Pe", "fit_Q_Pe", "pi_amp_Pe"))
        pg_has_fit = all(pg.get(k) is not None for k in ("fit_I_Pg", "fit_Q_Pg", "pi_amp_Pg"))

        # Amplitude plot requires data; amplitude-fit overlay requires both fit curve and value
        pe_has_amp = pe.get("amp_data_Pe") is not None
        pg_has_amp = pg.get("amp_data_Pg") is not None
        pe_has_amp_fit = pe_has_amp and all(pe.get(k) is not None for k in ("amp_fit_Pe", "A_amp_Pe"))
        pg_has_amp_fit = pg_has_amp and all(pg.get(k) is not None for k in ("amp_fit_Pg", "A_amp_Pg"))

        if plot:
            # Pe
            plot_rabi(
                self.qubit_index, I_Pe[round], Q_Pe[round], Gains_Pe[round],
                outerFolder, config, self.expt_name,
                title_start="Pe ", round_num=round + 1, fig_quality=200,
                plot_fit=pe_has_fit, plot_amplitude=pe_has_amp, plot_amplitude_fit=pe_has_amp_fit,
                I_cosine_fit=pe.get("fit_I_Pe"), Q_cosine_fit=pe.get("fit_Q_Pe"),
                amplitude_IQdata=pe.get("amp_data_Pe"), amplitude_fit=pe.get("amp_fit_Pe"),
                pi_amp=pe.get("pi_amp_Pe"), Amplitude_Value=pe.get("A_amp_Pe"),
                save_figs=False, optional_fname_ext="qtemperaturesPe", title=None,
            )
            # Pg
            plot_rabi(
                self.qubit_index, I_Pg[round], Q_Pg[round], Gains_Pg[round],
                outerFolder, config, self.expt_name,
                title_start="Pg ", round_num=round + 1, fig_quality=200,
                plot_fit=pg_has_fit, plot_amplitude=pg_has_amp, plot_amplitude_fit=pg_has_amp_fit,
                I_cosine_fit=pg.get("fit_I_Pg"), Q_cosine_fit=pg.get("fit_Q_Pg"),
                amplitude_IQdata=pg.get("amp_data_Pg"), amplitude_fit=pg.get("amp_fit_Pg"),
                pi_amp=pg.get("pi_amp_Pg"), Amplitude_Value=pg.get("A_amp_Pg"),
                save_figs=False, optional_fname_ext="qtemperaturesPg", title=None,
            )

        return rpm_fit_results_PePg

    def fit_one_rpm(self, I, Q, gains, round, pop = 'Pe'):
        """Fit one Rabi Population Measurement trace (for example, the Pg one or the Pe one) using fit_amp_rabi signature."""
        I = np.asarray(I)
        Q = np.asarray(Q)
        gains = np.asarray(gains)
        amplitude = np.sqrt(np.array(I) ** 2 + np.array(Q) ** 2)
        signal = None

        try:
            pi_amp, best_fit_cos, fit_I, fit_Q, A_amp, A_amp_err, amp_fit = fit_amp_rabi(signal, I, Q, amplitude, gains)
        except Exception:
            # Failed fit --> return None artifacts so plotting logic falls back to no-fit visualization.
            pi_amp = best_fit_cos = fit_I = fit_Q = amp_fit = None
            A_amp = A_amp_err = None

        rpm_fit_result = {
            f"pi_amp_{pop}": pi_amp,
            f"best_fit_cos_{pop}": best_fit_cos,
            f"fit_I_{pop}": fit_I,
            f"fit_Q_{pop}": fit_Q,
            f"A_amp_{pop}": float(A_amp) if A_amp is not None else None,
            f"A_amp_err_{pop}": float(A_amp_err) if A_amp_err is not None else None,
            f"amp_data_{pop}": amplitude,
            f"amp_fit_{pop}": amp_fit}

        return rpm_fit_result

def rabipopmeas_demo(data_dir, dataset='2025-04-15_21-24-46', QubitIndex=0, outerFolder = None):
    rpm = AnaRabiPopMeas(data_dir, dataset, QubitIndex)
    data = rpm.load_all() # needed so that it builds self.analysis_data, used in run_analysis()
    result = rpm.run_analysis(outerFolder=outerFolder)

    dates = result["dates_valid"]  # filtered dates (dates for successful fits only)
    A_amp_err_Pe = result["A_amp_err_Pe"] # Cosine fit amplitude value fit error for Pe pulse RPM
    A_amp_err_Pg = result["A_amp_err_Pg"] # Cosine fit amplitude value fit error for Pg pulse RPM
    A_amp_Pe = result["A_amp_Pe"] # Cosine fit amplitude value for Pe pulse RPM
    A_amp_Pg = result["A_amp_Pg"] # Cosine fit amplitude value for Pe pulse RPM
    qspec_ge_freqs = result["qspec_ge_freqs_valid"] # ge qubit frequency, used to calculate effective qubit temps
    h5_filenames = result["h5_filenames_valid"] # file names for which we were able to extracts data
    h5_paths = result["h5_paths_valid"] #file paths for the above filenames

    del rpm
    return dates,  A_amp_Pe, A_amp_Pg, A_amp_err_Pe, A_amp_err_Pg, qspec_ge_freqs, h5_filenames, h5_paths