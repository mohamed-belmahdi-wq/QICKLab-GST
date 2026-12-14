"""
RabiPopulationMeasurement.py

This experiment manages driving Rabi cycles to track and analyze natural population exchange.

Dependencies:
    - BaseQubitExperiment, analysis, hardware, numpy

Usage:
    Import the module and use the functions such as RabiPopulationMeasurement, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..analysis.plotting.live_plotting import live_plotting_rabi
from ..analysis.plotting.rabi_plotting import plot_rabi
from ..analysis.fit_tools.fit_tools import fit_amp_rabi

from ..hardware.programs.RabiPopulationMeasurementsPgProgram import RabiPopulationMeasurementsPgProgram
from ..hardware.programs.RabiPopulationMeasurementsPeProgram import RabiPopulationMeasurementsPeProgram
from .BaseQubitExperiment import BaseQubitExperiment
import numpy as np

class RabiPopulationMeasurement(BaseQubitExperiment):
    """
    Rabi population measurement on the |e>-->|f> transition. Runs two amplitude (gain) Rabi experiments:
    one starting from the |e> state (Pe sequence) and one from the |g> state (Pg sequence). Each experiment
    sweeps the qubit drive amplitude (qubit gain), measures I/Q response, computes the signal magnitude (sqrt(I^2+Q^2)), and
    optionally fits the data to extract the pi-pulse amplitude, cosine fits, and amplitude parameters from the magnitude fit.
    Results can be plotted and saved.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling RabiPopulationMeasurement.

    run() returns:
        - I_Pe, Q_Pe (np.ndarray): I and Q data for the Pe sequence.
        - gains_Pe (np.ndarray): pulse gains swept for Pe.
        - best_fit_cosine_Pe (dict): cosine fit result for Pe.
        - pi_amp_Pe (float): fitted pi-pulse amplitude for Pe.
        - A_amplitude_Pe (float): fitted amplitude value for Pe. Extracted from the cosine fit of the magnitude data (sqrt(I^2+Q^2)).
        - A_amplitude_err_Pe (float): error associated with A_amplitude_Pe, from magnitude fit (Pe).
        - amp_fit_Pe (np.ndarray): fitted amplitude (magnitude) curve (Pe).

        - I_Pg, Q_Pg (np.ndarray): I and Q data for the Pg sequence.
        - gains_Pg (np.ndarray): pulse gains swept for Pg.
        - best_fit_cosine_Pg (dict): cosine fit result for Pg.
        - pi_amp_Pg (float): fitted pi-pulse amplitude for Pg.
        - A_amplitude_Pg (float): fitted amplitude value for Pg. Extracted from the cosine fit of the magnitude data (sqrt(I^2+Q^2)).
        - A_amplitude_err_Pg (float): error associated with A_amplitude_Pg, from magnitude fit (Pg).
        - amp_fit_Pg (np.ndarray): fitted amplitude (magnitude) curve (Pg).

        - config (dict): configuration used for this experiment.
    """
    expt_name = "power_rabi_ef"
    required_exp_keys = []
    optional_exp_keys = []

    def run(self):
        allowed_expt_names = {"power_rabi_ef"}

        self.validate_expt_name(allowed_expt_names)

        print(self.config)

        # we define reps2 parameter for the Pe pulse sequence (since it has been shown to need more reps).
        # To make it sustainable, we just scale reps2 based on the reps value defined in the exp config.
        # The type of scaling that has worked din the past is reps = 200 and reps2 = 850, so we multiply by 4.25.
        reps = self.config["reps"]
        reps2 = int(round(reps * 4.25))  # 200 --> 850

        amp_rabi_Pe = RabiPopulationMeasurementsPeProgram(self.system_config['soccfg'], reps=reps2, final_delay=self.config['relax_delay'], cfg=self.config)
        if self.live_plot:
            thresholding = False
            I_Pe, Q_Pe, gains_Pe = live_plotting_rabi(self.QubitIndex, amp_rabi_Pe, thresholding, self.config, self.system_config, self.qick_verbose)
        else:
            iq_list_Pe = amp_rabi_Pe.acquire(self.system_config['soc'], soft_avgs=self.config["rounds"], progress=True)
            I_Pe = iq_list_Pe[self.QubitIndex][0, :, 0]
            Q_Pe = iq_list_Pe[self.QubitIndex][0, :, 1]
            gains_Pe = amp_rabi_Pe.get_pulse_param('qubit_pulse', "gain", as_array=True)

        # Compute amplitude data from I and Q data
        amplitude_data_Pe = np.sqrt(np.array(I_Pe) ** 2 + np.array(Q_Pe) ** 2)

        pi_amp_Pe, best_fit_cosine_Pe, fit_cosine_I_Pe, fit_cosine_Q_Pe, A_amplitude_Pe, A_amplitude_err_Pe, amp_fit_Pe = fit_amp_rabi(self.signal, I_Pe, Q_Pe, amplitude_data_Pe, gains_Pe)

        if self.save_figs:
            plot_rabi(self.QubitIndex, I_Pe, Q_Pe, gains_Pe, self.outerFolder, self.config, self.expt_name, title_start = 'Pe ', round_num = self.round_num,
                      fig_quality = 200, plot_fit = True, plot_amplitude=True, plot_amplitude_fit = True, I_cosine_fit = fit_cosine_I_Pe, Q_cosine_fit = fit_cosine_Q_Pe,
                      amplitude_IQdata = amplitude_data_Pe, amplitude_fit = amp_fit_Pe, pi_amp = pi_amp_Pe, Amplitude_Value = A_amplitude_Pe,
                     save_figs = self.save_figs, optional_fname_ext="qtemperaturesPe", title = None)


        amp_rabi_Pg = RabiPopulationMeasurementsPgProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=self.config['relax_delay'],
                                                        cfg=self.config)
        if self.live_plot:
            thresholding = False
            I_Pg, Q_Pg, gains_Pg = live_plotting_rabi(self.QubitIndex, amp_rabi_Pg, thresholding, self.config, self.system_config, self.qick_verbose)
        else:
            iq_list_Pg = amp_rabi_Pg.acquire(self.system_config['soc'], soft_avgs=self.config["rounds"], progress=True)
            I_Pg = iq_list_Pg[self.QubitIndex][0, :, 0]
            Q_Pg = iq_list_Pg[self.QubitIndex][0, :, 1]
            gains_Pg = amp_rabi_Pg.get_pulse_param('qubit_pulse', "gain", as_array=True)

        # Compute amplitude data from I and Q data
        amplitude_data_Pg = np.sqrt(np.array(I_Pg) ** 2 + np.array(Q_Pg) ** 2)

        pi_amp_Pg, best_fit_cosine_Pg, fit_cosine_I_Pg, fit_cosine_Q_Pg, A_amplitude_Pg, A_amplitude_err_Pg, amp_fit_Pg = fit_amp_rabi(self.signal, I_Pg, Q_Pg, amplitude_data_Pg, gains_Pg)

        if self.save_figs:
            plot_rabi(self.QubitIndex, I_Pg, Q_Pg, gains_Pg, self.outerFolder, self.config, self.expt_name, title_start='Pg ',
                      round_num=self.round_num,
                      fig_quality=200, plot_fit=True, plot_amplitude=True, plot_amplitude_fit=True, I_cosine_fit=fit_cosine_I_Pg,
                      Q_cosine_fit=fit_cosine_Q_Pg,
                      amplitude_IQdata=amplitude_data_Pg, amplitude_fit=amp_fit_Pg, pi_amp=pi_amp_Pg,
                      Amplitude_Value=A_amplitude_Pg,
                      save_figs=self.save_figs, optional_fname_ext="qtemperaturesPg", title=None)

        results_dictionary = {
            "I_Pe": I_Pe, "Q_Pe": Q_Pe, "gains_Pe": gains_Pe, "best_fit_cosine_Pe": best_fit_cosine_Pe,
            "pi_amp_Pe": pi_amp_Pe, "A_amplitude_Pe": A_amplitude_Pe, "A_amplitude_err_Pe": A_amplitude_err_Pe,
            "amp_fit_Pe": amp_fit_Pe,
            "I_Pg": I_Pg, "Q_Pg": Q_Pg, "gains_Pg": gains_Pg, "best_fit_cosine_Pg": best_fit_cosine_Pg,
            "pi_amp_Pg": pi_amp_Pg, "A_amplitude_Pg": A_amplitude_Pg, "A_amplitude_err_Pg": A_amplitude_err_Pg,
            "amp_fit_Pg": amp_fit_Pg
        }
        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary

