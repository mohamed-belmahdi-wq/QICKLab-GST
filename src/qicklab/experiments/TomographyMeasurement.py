"""
TomographyMeasurement.py

This runs the rotational permutations needed to build a map of your state density vectors.

Dependencies:
    - NetDrivers, analysis, csv, datetime, hardware, numpy, os, time

Usage:
    Import the module and use the functions such as TomographyMeasurement, run, bias_sweep, save_arrays as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..hardware.build_state import all_qubit_state
from ..hardware.build_task import add_qubit_experiment
import numpy as np
import csv
import datetime
import time
import os
from NetDrivers import E36300
from .. import BaseQubitExperiment
from ..hardware.programs.TomographyProgram import TomographyProgram
from ..analysis.plotting.tomography_and_charge_spec_plotting import plot_tomography

class TomographyMeasurement(BaseQubitExperiment):
    """
    Qubit tomography measurement across a DC bias sweep. Varies the qubit bias voltage,
    runs the tomography pulse sequence at each bias point, and records the I/Q response
    along with computed amplitudes. Used to map how the qubit's state projections
    evolve as a function of bias.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling TomographyMeasurement.

    Optional flags (set via `set_opt_flags`):
        - plot (bool): if True, plots tomography traces (I/Q vs. bias).
        - save (bool): if True, saves I/Q/amp arrays and the bias sweep values to CSV files.

    Methods:
        - run(start_volt, stop_volt, volt_pts):
            Executes the bias sweep, collects tomography data, and optionally plots/saves results.
        - bias_sweep(vsweep):
            Sweeps bias voltages, acquires I/Q and amplitude responses at each point.
        - save_arrays(vsweep, I_arr, Q_arr, amps_arr):
            Saves acquired data arrays to CSV files in the tomography results folder.

    run() returns:
        None
    """
    expt_name = "Tomography"
    required_exp_keys = []
    optional_exp_keys = ["plot"] # another option is "save" (default is False so it is not present in this list)

    def run(self, start_volt, stop_volt, volt_pts):
        allowed_expt_names = {"Tomography"}

        self.validate_expt_name(allowed_expt_names)

        plot, save = self.set_opt_flags("plot", "save")

        vsweep = np.linspace(start_volt, stop_volt, volt_pts, endpoint=True)
        I_list, Q_list, amps = self.bias_sweep(vsweep)

        if plot:
            plot_tomography(self.QubitIndex, self.outerFolder, vsweep, I_list, Q_list)

        if save:
            self.save_arrays(vsweep, I_list, Q_list, amps)

        return

    def bias_sweep(self, vsweep):
        Bias_PS_ip = ['192.168.0.44', '192.168.0.44', '192.168.0.44',
                      '192.168.0.41']  # IP address of bias PS (qubits 1-3 are the same PS)
        Bias_ch = [1, 2, 3, 1]  # Channel number of qubit 1-4 on associated PS
        qubit_index = int(self.QubitIndex)

        BiasPS = E36300(Bias_PS_ip[qubit_index], server_port=5025)

        BiasPS.setVoltage(0, Bias_ch[qubit_index])
        BiasPS.enable(Bias_ch[qubit_index])

        #prepare signal arrays
        I_arr = []
        Q_arr = []
        amps_arr = []

        for index, v in enumerate(vsweep):
            BiasPS.setVoltage(v, Bias_ch[qubit_index])
            time.sleep(8)

            tomography = TomographyProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=self.config['relax_delay'], cfg=self.config)
            iq_list = tomography.acquire(self.system_config['soc'], soft_avgs=self.config['rounds'], progress=True)
            I = iq_list[self.QubitIndex][0, :, 0]
            Q = iq_list[self.QubitIndex][0, :, 1]
            amps = np.sqrt(np.abs(I + 1j *Q))
            print(I)
            I_arr.append(I)
            Q_arr.append(Q)
            amps_arr.append(amps)
        BiasPS.disable(Bias_ch[qubit_index])
        print(I_arr)

        return I_arr, Q_arr, amps_arr

    def save_arrays(self, vsweep, I_arr, Q_arr, amps_arr):
        outerFolder_expt = os.path.join(self.outerFolder, 'tomography')
        os.makedirs(outerFolder_expt, exist_ok=True)
        now = datetime.datetime.now()
        formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")

        file_name_vsweep = os.path.join(outerFolder_expt,
                                      f"{formatted_datetime}_Tomography_Q{self.QubitIndex + 1}_vsweep")
        file_name_Iarr = os.path.join(outerFolder_expt,
                                      f"{formatted_datetime}_Tomography_Q{self.QubitIndex + 1}_Iarr")
        file_name_Qarr = os.path.join(outerFolder_expt,
                                      f"{formatted_datetime}_Tomography_Q{self.QubitIndex + 1}_Qarr")
        file_name_Amparr = os.path.join(outerFolder_expt,
                                        f"{formatted_datetime}_Tomography_Q{self.QubitIndex + 1}_Amparr")
        with open(f"{file_name_vsweep}.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(vsweep)
        with open(f"{file_name_Iarr}.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(I_arr)
        with open(f"{file_name_Qarr}.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(Q_arr)
        with open(f"{file_name_Amparr}.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(amps_arr)

        return
