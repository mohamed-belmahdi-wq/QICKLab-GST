"""
TWPAConsistencyMeasurement.py

This handles an automatic background check to ensure your hardware gain remains steady.

Dependencies:
    - BaseQubitExperiment, analysis, hardware, numpy, time, tqdm, windfreak

Usage:
    Import the module and use the functions such as TWPAConsistencyMeasurement, run, repeat_TWPA as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

import numpy as np
from windfreak import SynthHD
from tqdm import tqdm
import time
from ..hardware.programs.SingleToneSpectroscopyGEProgram import SingleToneSpectroscopyGEProgram
from ..analysis.plotting.res_plotting import plot_TWPA_gains, plot_res_sweeps
from .BaseQubitExperiment import BaseQubitExperiment
class TWPAConsistencyMeasurement(BaseQubitExperiment):
    """
    Consistency check of TWPA (Traveling Wave Parametric Amplifier) performance
    using resonator spectroscopy. Applies a fixed TWPA pump tone (frequency and power),
    then repeatedly sweeps the resonator probe frequency to monitor how the resonator
    response and extracted gains vary.

    On each repetition, the experiment records amplitude vs. probe frequency for every
    readout resonator, extracts the resonance frequency, and computes a simple TWPA gain
    metric as (max amplitude - min amplitude) for each resonator.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling TWPAConsistencyMeasurement.

    Optional flags (set via `set_opt_flags`):
        - do_plot_res_sweeps (bool): uses `plot_res_sweeps(..., TWPAConsistency=True, pump_power, pump_freq, num_points)`
          to show per-resonator spectra for each repetition.
        - plot_gains (bool): uses `plot_TWPA_gains` to summarize the extracted (max-min) amplitude
          per resonator across repetitions at the given pump settings.

    Methods:
        - run(pump_power, pump_freq, num_points):
            Configures the TWPA pump, performs repeated resonator sweeps, and optionally
            generates spectra and gain plots.
        - repeat_TWPA(fpts, pump_power, pump_freq, num_points):
            Executes the measurement loop across `num_points` repetitions.

    run() returns:
        None
    repeat_TWPA() returns:
        - resonance_vals (list[list[float]]): per-repetition resonance frequency for each resonator.
        - frequency_sweeps (list[np.ndarray]): amplitude spectra (resonator x freq) for each repetition.
        - gains (np.ndarray): (resonator x repetition) array of (max-min) amplitudes.
    """
    expt_name = "res_spec"
    required_exp_keys = []
    optional_exp_keys = ["do_plot_res_sweeps", "plot_gains"]

    def run(self, pump_power, pump_freq, num_points):
        allowed_expt_names = {"res_spec"}

        self.validate_expt_name(allowed_expt_names)

        do_plot_res_sweeps, plot_gains = self.set_opt_flags("do_plot_res_sweeps", "plot_gains")  # do not erase the comma, this is to unpack the tuple

        fpts = (np.linspace(self.exp_config["start"], self.exp_config["stop"], self.exp_config["steps"]))

        resonance_vals, frequency_sweeps, gains = self.repeat_TWPA(fpts, pump_power, pump_freq, num_points)

        if do_plot_res_sweeps:

            plot_res_sweeps(number_of_qubits = self.number_of_qubits, fpts = fpts, fcenter = None, frequency_sweeps = frequency_sweeps, power_sweep = None,
                            DAC_att = None, ADC_att = None, outerFolder = self.outerFolder, config = self.config, TWPAConsistency = True,
                            pump_power = pump_power, pump_freq = pump_freq, num_points = num_points)

        if plot_gains:
            plot_TWPA_gains(pump_power, pump_freq, num_points, gains, self.config, self.outerFolder)

        return

    def repeat_TWPA(self, fpts, pump_power, pump_freq, num_points):
        #power_sweep = np.linspace(start_power, stop_power, num_points)

        resonance_vals = []
        frequency_sweeps = []
        gains = np.zeros((len(self.config['res_freq_ge']), num_points))

        synth = SynthHD('/dev/ttyACM0')
        synth[0].frequency = pump_freq
        synth[0].power = pump_power
        synth[0].enable = True
        time.sleep(2)

        for n in range(num_points):
            amps = np.zeros((len(self.config['res_freq_ge']), len(fpts)))
            for index, f in enumerate(tqdm(fpts)):
                self.config["res_freq_ge"] = f
                prog = SingleToneSpectroscopyGEProgram(self.system_config['soccfg'], reps=self.exp_cfg["reps"], final_delay=0.5,
                                                     cfg=self.config)
                iq_list = prog.acquire(self.system_config['soc'], soft_avgs=self.exp_cfg["rounds"], progress=False)
                for i in range(len(self.config['res_freq_ge'])):
                    amps[i][index] = np.abs(iq_list[i][:, 0] + 1j * iq_list[i][:, 1])
                    gains[i][n] = np.max(amps[i]) - np.min(amps[i])
            amps = np.array(amps)
            frequency_sweeps.append(amps)

            freq_res = []
            for i in range(len(self.config['res_freq_ge'])):
                freq_res.append(fpts[np.argmin(amps[i])])
            resonance_vals.append(freq_res)
        synth[0].enable = False

        return resonance_vals, frequency_sweeps, gains