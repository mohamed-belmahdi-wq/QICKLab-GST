"""
LengthRabiMeasurement.py

This handles the alternative calibration approach which fixes the drive power and sweeps pulse duration to set pi-pulses.

Dependencies:
    - BaseQubitExperiment, analysis, hardware, numpy

Usage:
    Import the module and use the functions such as LengthRabiMeasurement, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..hardware.programs.LengthRabiGEProgram import LengthRabiGEProgram
from ..analysis.plotting.live_plotting import live_plotting_rabi
from ..analysis.plotting.rabi_plotting import plot_rabi
from ..analysis.fit_tools import fit_amp_rabi
from .BaseQubitExperiment import BaseQubitExperiment
import numpy as np

class LengthRabiMeasurement(BaseQubitExperiment):
    """
    Length Rabi experiment on the |g>-->|e> transition, sweeping the qubit pulse length
    while measuring I/Q response. The amplitude (magnitude) is derived from the data
    and optionally fit to extract the pi-pulse length. Results can be plotted or saved.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling LengthRabiMeasurement.

    Optional flags for this experiment (set via `set_opt_flags`):
        - thresholding (bool, default = False): apply readout thresholding.

    run() returns:
        - I, Q (np.ndarray): averaged in-phase and quadrature readout data.
        - lengths (np.ndarray): pulse lengths used (sweep axis).
        - best_signal_fit (dict): best cosine fit result (if fit_data=True).
        - pi_len (float): fitted pi-pulse length (if fit_data=True).
        - config (dict): configuration used for this experiment.
    """
    expt_name = "length_rabi_ge"
    required_exp_keys = []
    optional_exp_keys = []

    def run(self):
        allowed_expt_names = {"length_rabi_ge"}

        self.validate_expt_name(allowed_expt_names)

        thresholding, = self.set_opt_flags("thresholding")

        amp_rabi = LengthRabiGEProgram(
            self.system_config['soccfg'],
            reps=self.config['reps'],
            final_delay=self.config['relax_delay'],
            cfg=self.config
        )

        if self.live_plot:
            I, Q, lengths = live_plotting_rabi(self.QubitIndex, amp_rabi, thresholding, self.config, self.system_config,
                                                  self.qick_verbose)
        else:
            iq_list = amp_rabi.acquire(
                self.system_config['soc'],
                soft_avgs=self.config["rounds"],
                progress=self.qick_verbose
            )

            I = iq_list[self.QubitIndex][0, :, 0]
            Q = iq_list[self.QubitIndex][0, :, 1]

            #get the lens that were used so you can use to plot on the x axis
            lengths = amp_rabi.get_pulse_param('qubit_pulse', "length", as_array=True)

        # Compute amplitude data from I and Q data
        amplitude_data = np.sqrt(np.array(I) ** 2 + np.array(Q) ** 2)

        signal = None
        if self.fit_data:
            pi_len, best_signal_fit, q1_fit_cosine_I, q1_fit_cosine_Q, _, _, _ = fit_amp_rabi(signal, I, Q, amplitude_data, lengths)

        if self.save_figs:  # but plotting and saving the plots is optional
            if self.fit_data:
                plot_rabi(self.QubitIndex, I, Q, lengths, self.outerFolder, self.config, self.expt_name,
                          round_num=self.round_num,
                          fig_quality=self.fig_quality, plot_fit=True, plot_amplitude=False,
                          plot_amplitude_fit=False,
                          I_cosine_fit=q1_fit_cosine_I,
                          Q_cosine_fit=q1_fit_cosine_Q, amplitude_IQdata=None, amplitude_fit=None, pi_amp=pi_len,
                          Amplitude_Value=None, save_figs=self.save_figs)

            else:
                plot_rabi(self.QubitIndex, I, Q, lengths, self.outerFolder, self.config, self.expt_name,
                          round_num=self.round_num,
                          fig_quality=self.fig_quality, plot_fit=False, plot_amplitude=False,
                          plot_amplitude_fit=False,
                          I_cosine_fit=None, Q_cosine_fit=None, amplitude_IQdata=None, amplitude_fit=None,
                          pi_amp=None, Amplitude_Value=None, save_figs=self.save_figs)

        best_signal_fit, pi_len = plot_rabi( I, Q, lengths, config = self.config)
        results_dictionary = {"I": I, "Q": Q, "lengths": lengths, "best_signal_fit": best_signal_fit, "pi_len": pi_len}
        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary
