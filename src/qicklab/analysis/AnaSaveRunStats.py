"""
AnaSaveRunStats.py

This script gathers important summary numbers, like T1 and T2, into one file. It allows you to compare performance across different fridge cooldowns.

Dependencies:
    - AnalysisClass, h5py, json, os

Usage:
    Import the module and use the functions such as SaveRunData, run as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import json
import h5py
import os
from .AnalysisClass import AnalysisClass

## >TODO< Bring this class into line with the base analysis class conventions
## For instance, this class has the wrong name, it has no demo function.
class SaveRunData(AnalysisClass):
    folder = "study_data"

    required_ana_keys = ["run_notes", "run_number"]
    optional_ana_keys = []

    def run(self, date_times_res_spec, date_times_q_spec, date_times_pi_amps, date_times_t1, date_times_t2r,
            date_times_t2e, res_freqs, q_freqs, pi_amps, t1_vals, t1_errs, t1_std_values, t1_mean_values, t2r_vals,
            t2r_errs, t2r_mean_values, t2r_std_values, t2e_vals, t2e_errs, t2e_mean_values, t2e_std_values):
        ######## save run statistics to the run_stats folder so we can compare/plot to previous runs later #############

        # t1_vals and t1_errs are lists each containing N lists with data, where N is number of qubits
        # std_values and mean_values are dictionaries each with the mean/std values for each qubit
        # run_number is an int, it starts from the first run with qubits
        # run_notes is a string containing brief information about updates to the setup this run
        # last_date is the last date and time saved, use this to say what date the run was on

        last_date = date_times_t1[max(date_times_t1.keys())][-1] if date_times_t1[
            max(date_times_t1.keys())] else None

        run_stats_folder = f"run_stats/{self.fridge}/run{self.run_number}/"
        os.makedirs(run_stats_folder, exist_ok=True)
        filename = run_stats_folder + 'experiment_data.h5'

        with h5py.File(filename, 'w') as hf:
            # Save dictionaries as JSON strings in attributes
            hf.attrs['date_times_res_spec'] = json.dumps(date_times_res_spec)
            hf.attrs['res_freqs'] = json.dumps(res_freqs)

            hf.attrs['date_times_q_spec'] = json.dumps(date_times_q_spec)
            hf.attrs['q_freqs'] = json.dumps(q_freqs)

            hf.attrs['date_times_pi_amps'] = json.dumps(date_times_pi_amps)
            hf.attrs['pi_amp'] = json.dumps(pi_amps)

            hf.attrs['date_times_t1'] = json.dumps(date_times_t1)
            hf.attrs['t1_vals'] = json.dumps(t1_vals)
            hf.attrs['t1_errs'] = json.dumps(t1_errs)
            hf.attrs['t1_std_values'] = json.dumps(t1_std_values)
            hf.attrs['t1_mean_values'] = json.dumps(t1_mean_values)

            hf.attrs['date_times_t2r'] = json.dumps(date_times_t2r)
            hf.attrs['t2r_vals'] = json.dumps(t2r_vals)
            hf.attrs['t2r_errs'] = json.dumps(t2r_errs)
            hf.attrs['t2r_mean_values'] = json.dumps(t2r_mean_values)
            hf.attrs['t2r_std_values'] = json.dumps(t2r_std_values)

            hf.attrs['date_times_t2e'] = json.dumps(date_times_t2e)
            hf.attrs['t2e_vals'] = json.dumps(t2e_vals)
            hf.attrs['t2e_errs'] = json.dumps(t2e_errs)
            hf.attrs['t2e_mean_values'] = json.dumps(t2e_mean_values)
            hf.attrs['t2e_std_values'] = json.dumps(t2e_std_values)

            # Save run_number as an attribute
            hf.attrs['run_number'] = self.run_number

            # Save run_notes and last_date as attributes
            hf.attrs['run_notes'] = self.run_notes
            hf.attrs['last_date'] = last_date

