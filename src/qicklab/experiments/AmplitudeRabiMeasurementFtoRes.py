"""
AmplitudeRabiMeasurementFtoRes.py

This loops over Rabi drives exchanging states between the f level and the cavity.

Dependencies:
    - BaseQubitExperiment, analysis, hardware, numpy

Usage:
    Import the module and use the functions such as AmplitudeRabiMeasurementFtoRes, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..hardware.programs.AmplitudeRabiProgramFtoRes import AmplitudeRabiProgramFtoRes
from ..analysis.live_plot_tools import live_plotting_rabi
from ..analysis.plot_tools import plot_rabi
from .BaseQubitExperiment import BaseQubitExperiment
from ..analysis.fit_tools import fit_amp_rabi
from .. import BaseQubitExperiment
import numpy as np

class AmplitudeRabiMeasurementFtoRes(BaseQubitExperiment):
    """
    Run an amplitude Rabi experiment on the |f>-->resonator transition by applying a sequence of pi pulses (|g>-->|e>
    and |e>-->|f>) followed by a probe pulse sweeping the drive amplitude on the f-->res transition. The qubit state
    is measured through the resonator response (I/Q). Data can optionally be fit to extract the effective pi-pulse
    amplitude for this transition and plotted or saved. Parameters are inherited from BaseQubitExperiment; defaults
    are set there, and any you wish to change must be passed explicitly when calling AmplitudeRabiMeasurementFtoRes.

    Optional flags for this experiment (set via `set_opt_flags`):
        - thresholding (bool, default=False): apply readout thresholding.
        - save_shots (bool, default=True): save all raw single-shot data.

    Inherited options (from BaseQubitExperiment):
        - live_plot (bool): if True, update a live Rabi plot during acquisition.
        - fit_data (bool): if True, fit cosine oscillations to extract pi-pulse amplitude.
        - save_figs (bool): if True, save plots to `outerFolder`.
        - qick_verbose (bool): if True, show progress bars and debug info.

    run() returns:
        - I, Q (np.ndarray): averaged in-phase and quadrature readout data (always returned).
        - Ishots, Qshots (np.ndarray): raw single-shot I/Q data (returned if save_shots=True).
        - gains (np.ndarray): pulse amplitudes used (x-axis of Rabi scan, always returned).
        - best_signal_fit (dict): best fit result from cosine model (returned if fit_data=True).
        - pi_amp (float): fitted pi-pulse amplitude (returned if fit_data=True).
        - config (dict): configuration used for this experiment (always returned).
    """
    expt_name = "power_rabi_ftores"
    required_exp_keys = []
    optional_exp_keys = [] # thresholding is an option, but the default is False (not present in optional_exp_keys, see set_opt_flags)

    def run(self):
        allowed_expt_names = {"power_rabi_ftores"}

        self.validate_expt_name(allowed_expt_names)

        thresholding, save_shots = self.set_opt_flags("thresholding", "save_shots")
        print(self.config)
        amp_rabi = AmplitudeRabiProgramFtoRes(self.system_config['soccfg'], reps=self.config['reps'], final_delay=self.config['relax_delay'], cfg=self.config)

        if self.live_plot:
            I, Q, gains = live_plotting_rabi(self.QubitIndex, amp_rabi, thresholding, self.config, self.system_config,
                                             self.qick_verbose)
        else:
            # Send the complied program that was set above to the qick hardware using soc
            # Tell how many times to repeat using the rounds function, and the definition will do that many measurements
            # and average over those
            # progress=True shows you the bar as data is being collected. maybe disable for speed in the future
            # The QICK will run the 'body' method in AmplitudeRabiProgram repeatedly for the iterations set in the
            # initalize loop when this aquire def is used
            if thresholding:
                iq_list = amp_rabi.acquire(self.system_config['soc'], soft_avgs=self.config["rounds"],
                                           threshold=self.system_config['readout_cfg']["threshold"],
                                           angle=self.system_config['readout_cfg']["ro_phase"],
                                           progress=self.qick_verbose)
            else:
                iq_list = amp_rabi.acquire(self.system_config['soc'], soft_avgs=self.config["rounds"],
                                           progress=self.qick_verbose)

            I = iq_list[self.QubitIndex][0, :, 0]
            Q = iq_list[self.QubitIndex][0, :, 1]
            # get the gains that were used so you can use to plot on the x axis
            gains = amp_rabi.get_pulse_param('qubit_pulse', "gain", as_array=True)

        # Compute amplitude data from I and Q data
        amplitude_data = np.sqrt(np.array(I) ** 2 + np.array(Q) ** 2)

        signal = None  # 'I', 'Q'
        if self.fit_data:
            pi_amp, best_signal_fit, q1_fit_cosine_I, q1_fit_cosine_Q, _, _, _ = fit_amp_rabi(signal, I, Q, amplitude_data, gains)

        if self.save_figs:  # but plotting and saving the plots is optional
            if self.fit_data:
                plot_rabi(self.QubitIndex, I, Q, gains, self.outerFolder, self.config, self.expt_name,
                          round_num=self.round_num,
                          fig_quality=self.fig_quality, plot_fit=True, plot_amplitude=False,
                          plot_amplitude_fit=False,
                          I_cosine_fit=q1_fit_cosine_I,
                          Q_cosine_fit=q1_fit_cosine_Q, amplitude_IQdata=None, amplitude_fit=None, pi_amp=pi_amp,
                          Amplitude_Value=None, save_figs=self.save_figs)

            else:
                plot_rabi(self.QubitIndex, I, Q, gains, self.outerFolder, self.config, self.expt_name,
                          round_num=self.round_num,
                          fig_quality=self.fig_quality, plot_fit=False, plot_amplitude=False,
                          plot_amplitude_fit=False,
                          I_cosine_fit=None, Q_cosine_fit=None, amplitude_IQdata=None, amplitude_fit=None,
                          pi_amp=None, Amplitude_Value=None, save_figs=self.save_figs)


        if save_shots:
            if self.fit_data:
                raw_0 = amp_rabi.get_raw()  # I,Q data without normalizing to readout window, subtracting readout offset, or rotation/thresholding
                Ishots = raw_0[self.QubitIndex][:, :, 0, 0]
                Qshots = raw_0[self.QubitIndex][:, :, 0, 1]
                return I, Q, Ishots, Qshots, gains, best_signal_fit, pi_amp, self.config
            else:
                raw_0 = amp_rabi.get_raw()  # I,Q data without normalizing to readout window, subtracting readout offset, or rotation/thresholding
                Ishots = raw_0[self.QubitIndex][:, :, 0, 0]
                Qshots = raw_0[self.QubitIndex][:, :, 0, 1]
                return I, Q, Ishots, Qshots, gains, self.config

        else:
            if self.fit_data:
                results_dictionary = {"I": I, "Q": Q, "gains": gains, "best_signal_fit": best_signal_fit,
                                      "pi_amp": pi_amp, }
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
            else:
                results_dictionary = {"I": I, "Q": Q, "gains": gains}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
