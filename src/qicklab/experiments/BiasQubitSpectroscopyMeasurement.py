"""
BiasQubitSpectroscopyMeasurement.py

This wraps up the sweeps mapping your qubit frequency to external magnetic flux biases. It generates tuning curves.

Dependencies:
    - NetDrivers, analysis, hardware, numpy, time

Usage:
    Import the module and use the functions such as BiasQubitSpectroscopyMeasurement, run, sweep_bias as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..hardware.programs.BiasQubitSpectroscopyProgram import BiasQubitSpectroscopyProgram
from ..hardware.build_state import all_qubit_state
from ..hardware.build_task import add_qubit_experiment
import numpy as np
import time
from NetDrivers import E36300
from .. import BaseQubitExperiment
from ..analysis.plotting.tomography_and_charge_spec_plotting import plot_sweeps, plot2d

class BiasQubitSpectroscopyMeasurement(BaseQubitExperiment):
    """
    Bias qubit spectroscopy experiment that sweeps the DC bias voltage of a qubit and records its
    spectroscopy response. For each bias point, a spectroscopy program is run to measure I/Q signals,
    amplitudes (signal magnitude), and resonant frequencies. Optionally, the results can be plotted as
    voltage sweeps or 2D maps.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized; defaults are
    set there, and any parameters you wish to change must be passed explicitly when calling
    BiasQubitSpectroscopyMeasurement.

    Optional flags (set via set_opt_flags):
    - plot_sweeps (bool, default True): Plots I and Q spectra as line traces vs. frequency for each bias voltage.
    - plot_2d (bool, default True): Plots a 2D colormap of amplitude vs. frequency and bias voltage.

    Methods:
        - run(start_volt, stop_volt, volt_pts):
            - calls on`sweep_bias(...)`
            - optionally generates plots, and returns None.
        - sweep_bias(vsweep): performs the bias sweep and data acquisition.

    Returns:
        - run(): None (optionally generates and saves plots)
        - sweep_bias():
            * I_arr, Q_arr (list[np.ndarray]): I/Q data at each bias voltage.
            * amps_arr (list[np.ndarray]): signal magnitude at each bias voltage.
            * freq_arr (list[np.ndarray]): frequency points used at each bias voltage.
    """
    expt_name = "bias_qubit_spec_ge"
    required_exp_keys = []
    optional_exp_keys = ["plot_sweeps", "plot_2d"]

    def run(self, start_volt, stop_volt, volt_pts):

        allowed_expt_names = {"bias_qubit_spec_ge"}

        self.validate_expt_name(allowed_expt_names)

        plot_sweeps, plot_2d = self.set_opt_flags("plot_sweeps", "plot_2d")

        vsweep = np.linspace(start_volt, stop_volt, volt_pts, endpoint=True)
        Is, Qs, amps, freqs = self.sweep_bias(vsweep)

        if plot_sweeps:
            plot_sweeps(self.QubitIndex, self.outerFolder, vsweep, Is, Qs, freqs)

        if plot_2d:
            plot2d(self.QubitIndex, self.outerFolder,vsweep, Is, Qs, amps, freqs)

        return

    def sweep_bias(self, vsweep):

        Bias_PS_ip = ['192.168.0.44', '192.168.0.44', '192.168.0.44', '192.168.0.41'] #IP address of bias PS (qubits 1-3 are the same PS)
        Bias_ch = [1, 2, 3, 1] #Channel number of qubit 1-4 on associated PS
        qubit_index = int(self.QubitIndex)

        print(f"Qubit_index {qubit_index}")
        print(f"PSip {Bias_PS_ip[qubit_index]}")
        print(f"PSch {Bias_ch[qubit_index]}")
        BiasPS = E36300(Bias_PS_ip[qubit_index], server_port = 5025)

        BiasPS.setVoltage(0, Bias_ch[qubit_index])
        BiasPS.enable(Bias_ch[qubit_index])

        I_arr = []
        Q_arr = []
        amps_arr = []
        freq_arr = []

        for index, v in enumerate(vsweep):
            print(f"Setting bias to {v}V")
            BiasPS.setVoltage(v, Bias_ch[qubit_index])
            time.sleep(5)


            qspec = BiasQubitSpectroscopyProgram(self.system_config['soc'], reps=self.config['reps'], final_delay = self.exp_cfg['relax_delay'], cfg=self.config)
            iq_list = qspec.acquire(self.system_config['soc'], soft_avgs = self.exp_cfg["rounds"], progress=True)
            I = iq_list[self.QubitIndex][0, :, 0]
            Q = iq_list[self.QubitIndex][0, :, 1]
            amps = np.abs(I + 1j * Q)
            freqs = qspec.get_pulse_param('qubit_pulse', "freq", as_array=True)
            print(freqs)
            I_arr.append(I)
            Q_arr.append(Q)
            amps_arr.append(amps)
            freq_arr.append(freqs)
        BiasPS.disable(Bias_ch[qubit_index])

        '''outerFolder_expt = os.path.join(self.outerFolder, 'bias_spec')
        os.makedirs(outerFolder_expt, exist_ok=True)
        now = datetime.datetime.now()
        formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")
        file_name_Iarr = os.path.join(outerFolder_expt, f"{formatted_datetime}_BiasSpec_Q{self.QubitIndex + 1}_Iarr")
        file_name_Qarr = os.path.join(outerFolder_expt, f"{formatted_datetime}_BiasSpec_Q{self.QubitIndex + 1}_Qarr")
        file_name_Amparr = os.path.join(outerFolder_expt, f"{formatted_datetime}_BiasSpec_Q{self.QubitIndex + 1}_Amparr")
        #file_name_freqarr = os.path.join(outerFolder_expt, f"{formatted_datetime}_BiasSpec_Q{self.QubitIndex + 1}_freqarr")
        with open(f"{file_name_Iarr}.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(I_arr)
        with open(f"{file_name_Qarr}.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(Q_arr)
        with open(f"{file_name_Amparr}.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(amps_arr)
        # with open(f"{file_name_freqarr}.csv", 'w', newline='') as f:
        #     writer = csv.writer(f)
        #     writer.writerows(freq_arr)'''

        return I_arr, Q_arr, amps_arr, freq_arr

