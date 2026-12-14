"""
PunchoutMeasurement.py

This sweeps the readout power to find where the cavity breaks and goes nonlinear. Use it to determine exactly where you 'punch out'.

Dependencies:
    - BaseQubitExperiment, analysis, hardware, numpy, tqdm

Usage:
    Import the module and use the functions such as PunchoutMeasurement, run, sweep_power as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..hardware.programs.SingleToneSpectroscopyGEProgram import SingleToneSpectroscopyGEProgram
from ..analysis.plotting.res_plotting import plot_center_shift, plot_res_sweeps
from .BaseQubitExperiment import BaseQubitExperiment
import numpy as np
from tqdm import tqdm

class PunchoutMeasurement(BaseQubitExperiment):
    """
    Punchout (resonator) spectroscopy experiment. Sweeps probe power (resonator gain) and performs
    single-tone frequency measurements to track how resonator frequencies shift with increasing drive.
    Optionally plots resonance center vs. probe gain and full resonance spectra across the sweep.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling PunchoutMeasurement.

    Optional flags (set via `set_opt_flags`):
        - plot_Center_shift (bool, default True): plot resonator center frequency vs. probe gain for each qubit.
        - do_plot_res_sweeps (bool, default True): plot resonance spectra vs. frequency for each probe gain.

    Methods:
        - run(...): Executes the punchout measurement, runs power sweeps, and generates plots if enabled.
        - sweep_power(...): Called inside run() function. Sweeps probe power, acquires frequency responses,
                            extracts resonance centers, and returns raw sweep data.

    Returns:
        - run(): None (optionally generates and saves plots)
        -sweep_power(): (used for plotting)
            - resonance_vals (list[list[float]]): extracted resonant frequencies at each power (gain) step.
            - power_sweep (np.ndarray): probe power values (resonator gain).
            - frequency_sweeps (list[np.ndarray]): amplitude vs. frequency responses for each resonator gain.
    """
    expt_name = "res_spec"
    required_exp_keys = []
    optional_exp_keys = ["plot_Center_shift", "do_plot_res_sweeps"]

    def run(self, start_gain, stop_gain, num_points, DAC_att, ADC_att):
        allowed_expt_names = {"res_spec"}

        self.validate_expt_name(allowed_expt_names)

        plot_Center_shift, do_plot_res_sweeps = self.set_opt_flags("plot_Center_shift", "do_plot_res_sweeps")

        fpts = self.exp_cfg["start"] + self.exp_cfg["step_size"] * np.arange(self.exp_cfg["steps"])

        fcenter = self.config['res_freq_ge']

        resonance_vals, power_sweep, frequency_sweeps = self.sweep_power(fpts, fcenter, start_gain, stop_gain, num_points)

        if plot_Center_shift:
            plot_center_shift(self.number_of_qubits, resonance_vals, power_sweep, DAC_att, ADC_att, self.outerFolder)

        if do_plot_res_sweeps:
            plot_res_sweeps(self.number_of_qubits, fpts, fcenter, frequency_sweeps, power_sweep, DAC_att, ADC_att,self.outerFolder, self.config)

        return

    def sweep_power(self, fpts, fcenter, start_gain, stop_gain, num_points):
        power_sweep = np.linspace(start_gain, stop_gain, num_points)

        resonance_vals = []
        frequency_sweeps = []
        for p in power_sweep:
            power = round(p, 3)
            self.config['res_gain_ge'] = [power for i in range(0, self.number_of_qubits)]
            amps = np.zeros((len(fcenter), len(fpts)))
            for index, f in enumerate(tqdm(fpts)):
                self.config["res_freq_ge"] = fcenter + f
                prog = SingleToneSpectroscopyGEProgram(self.system_config['soccfg'], reps=self.exp_cfg["reps"], final_delay=0.5,
                                                     cfg=self.config)
                iq_list = prog.acquire(self.system_config['soc'], soft_avgs=self.exp_cfg["rounds"], progress=False)
                for i in range(len(self.config['res_freq_ge'])):
                    amps[i][index] = np.abs(iq_list[i][:, 0] + 1j * iq_list[i][:, 1])
            amps = np.array(amps)
            frequency_sweeps.append(amps)

            freq_res = []
            for i in range(self.number_of_qubits):
                freq_res.append(round(float(fpts[np.argmin(amps[i])] + fcenter[i]), 3))
            resonance_vals.append(freq_res)
        return resonance_vals, power_sweep, frequency_sweeps