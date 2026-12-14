"""
QubitSpectroscopyMeasurementGE.py

This is the main experiment script for mapping the standard g-e transition peak. You'll run this to ensure the qubit has not moved.

Dependencies:
    - BaseQubitExperiment, analysis, hardware

Usage:
    Import the module and use the functions such as QubitSpectroscopyMeasurementGE, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..hardware.programs.PulseProbeSpectroscopyGEProgram import PulseProbeSpectroscopyGEProgram
from ..analysis.plotting.live_plotting import live_plotting_qspec
from ..analysis.plotting.qspec_plotting import plot_spec_results_individually
from ..analysis.fit_tools.fit_tools import fit_lorentzian_IQ
from .BaseQubitExperiment import BaseQubitExperiment
class QubitSpectroscopyMeasurementGE(BaseQubitExperiment):
    """
    Qubit spectroscopy on the |g>-->|e> transition. It is assumed that the qubit starts off in the ground state.
    This experiment sweeps the probe frequency across the |g>-->|e> transition while measuring I/Q response.
    Optionally fits the spectrum to a Lorentzian to extract the resonance frequency and linewidth (FWHM).
    Results can also be plotted and saved.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling QubitSpectroscopyMeasurementGE.

    Optional flags (set via `set_opt_flags`):
        - return_fwhm (bool, default True): if True, includes the fitted FWHM in the returned values.

    run() returns:
        If fit_data=True and return_fwhm=True:
            - I, Q (np.ndarray): I and Q data across the frequency sweep.
            - freqs (np.ndarray): probe frequencies used.
            - I_fit, Q_fit (np.ndarray): Lorentzian fit curves for I and Q.
            - largest_amp_curve_mean (float): fitted resonance frequency.
            - largest_amp_curve_fwhm (float): fitted linewidth (FWHM).
            - fit_err (float): fit error.
            - config (dict): configuration used for this experiment.

        If fit_data=True and return_fwhm=False:
            - same as above, but without FWHM.

        If fit_data=False:
            - I, Q (np.ndarray), freqs (np.ndarray), and config (dict).
    """
    expt_name = "qubit_spec_ge" # other options are "qubit_spec_ge_extended" and "qubit_spec_ge_high_gain"
    required_exp_keys = []
    optional_exp_keys = ["return_fwhm"]

    def run(self):

        allowed_expt_names = {
            "qubit_spec_ge",
            "qubit_spec_ge_extended",
            "qubit_spec_ge_high_gain"}

        self.validate_expt_name(allowed_expt_names)

        return_fwhm, = self.set_opt_flags("return_fwhm") # do not erase the comma, this is to unpack the tuple

        qspec = PulseProbeSpectroscopyGEProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=0.5,
                                                cfg=self.config)

        if self.live_plot:
            I, Q, freqs = live_plotting_qspec(self.QubitIndex, qspec, self.config, self.system_config, self.qick_verbose)
        else:
            iq_list = qspec.acquire(self.system_config['soc'], soft_avgs=self.exp_cfg["rounds"], progress=self.qick_verbose)
            I = iq_list[self.QubitIndex][0, :, 0]
            Q = iq_list[self.QubitIndex][0, :, 1]
            freqs = qspec.get_pulse_param('qubit_pulse', "freq", as_array=True)

        if self.fit_data: # if we want to talk to the qubit after this experiment, fit_data must be set to True so we can get the qubit freq
            metric_freq = self.expt_config['VNA_qubit'][self.QubitIndex] # initial qubit freq estimate
            I_fit, Q_fit, largest_amp_curve_mean, largest_amp_curve_fwhm, fit_err = fit_lorentzian_IQ(I, Q, freqs, metric_freq)

        if self.save_figs: # but plotting and saving the plots is optional
            if self.fit_data:
                plot_spec_results_individually(I, Q, freqs, energy_transition="ge", title_start='', plot_fit=True, largest_amp_curve_mean=largest_amp_curve_mean,
                                                largest_amp_curve_fwhm=largest_amp_curve_fwhm, I_fit=I_fit, Q_fit=Q_fit, qubit_index=self.QubitIndex, config=self.config,
                                                outer_folder=self.outerFolder, expt_name=self.expt_name,fig_quality=100)
            else:
                plot_spec_results_individually(I, Q, freqs, energy_transition="ge", title_start='', plot_fit=False,
                                               largest_amp_curve_mean=None,
                                               largest_amp_curve_fwhm=None, I_fit=None, Q_fit=None,
                                               qubit_index=self.QubitIndex, config=self.config,
                                               outer_folder=self.outerFolder, expt_name=self.expt_name,
                                               fig_quality=100)

        if self.fit_data:
            if return_fwhm:

                results_dictionary = {"I": I, "Q": Q, "freqs": freqs, "I_fit": I_fit, "Q_fit": Q_fit,
                                      "largest_amp_curve_mean": largest_amp_curve_mean,
                                      "largest_amp_curve_fwhm": largest_amp_curve_fwhm, "fit_err": fit_err}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
            else:
                results_dictionary = {"I": I, "Q": Q, "freqs": freqs, "I_fit": I_fit, "Q_fit": Q_fit,
                                      "largest_amp_curve_mean": largest_amp_curve_mean, "fit_err": fit_err}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
        else:
            results_dictionary = {"I": I, "Q": Q, "freqs": freqs}
            config_dictionary = {"config": self.config}
            return results_dictionary, config_dictionary

