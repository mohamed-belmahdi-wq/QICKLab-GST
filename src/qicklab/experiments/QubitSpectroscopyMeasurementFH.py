"""
QubitSpectroscopyMeasurementFH.py

This is a focused spectroscopy test that looks for the frequency of the f-h transition.

Dependencies:
    - BaseQubitExperiment, analysis, config, hardware

Usage:
    Import the module and use the functions such as QubitSpectroscopyMeasurementFH, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..config.ExperimentConfig import fh_freqs
from ..hardware.programs.PulseProbeSpectroscopyFHProgram import PulseProbeSpectroscopyFHProgram
from ..analysis.plotting.live_plotting import live_plotting_qspec
from ..analysis.plotting.qspec_plotting import plot_spec_results_individually
from ..analysis.fit_tools.fit_tools import fit_lorentzian_IQ
from .BaseQubitExperiment import BaseQubitExperiment
class QubitSpectroscopyMeasurementFH(BaseQubitExperiment):
    """
    Qubit spectroscopy on the |f>-->|h> transition. Prepares the qubit in |f> with
    pi pulses on |g>-->|e> and |e>-->|f>, then sweeps probe frequency across the |f>-->|h>
    transition while measuring I/Q response. Optionally fits the spectrum to a
    Lorentzian to extract the resonance frequency and linewidth (FWHM). Results
    can also be plotted and saved.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling QubitSpectroscopyMeasurementFH.

    Optional flags (set via `set_opt_flags`):
        - return_fwhm (bool, default True): if True, includes the fitted FWHM in the returned values.

    run() returns:
        If fit_data=True and return_fwhm=True:
            - fhI, fhQ (np.ndarray): I and Q data across the frequency sweep.
            - fhfreqs (np.ndarray): probe frequencies used.
            - I_fit_fh, Q_fit_fh (np.ndarray): Lorentzian fit curves for I and Q.
            - largest_amp_curve_mean_fh (float): fitted resonance frequency.
            - largest_amp_curve_fwhm_fh (float): fitted linewidth (FWHM).
            - fit_err_fh (float): fit error.
            - config (dict): configuration used for this experiment.

        If fit_data=True and return_fwhm=False:
            - same as above, but without FWHM.

        If fit_data=False:
            - fhI, fhQ (np.ndarray), fhfreqs (np.ndarray), and config (dict).
    """
    expt_name = "qubit_spec_fh"
    required_exp_keys = []
    optional_exp_keys = ["return_fwhm"]

    def run(self):
        allowed_expt_names = {"qubit_spec_fh"}

        self.validate_expt_name(allowed_expt_names)

        return_fwhm, = self.set_opt_flags("return_fwhm") # do not erase the comma, this is to unpack the tuple

        fhqspec = PulseProbeSpectroscopyFHProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=0.5, cfg=self.config)

        if self.live_plot:
            fhI, fhQ, fhfreqs = live_plotting_qspec(self.QubitIndex, fhqspec, self.config, self.system_config, self.qick_verbose)
        else:
            fhiq_list = fhqspec.acquire(self.system_config['soc'], soft_avgs=self.exp_cfg["rounds"], progress=self.qick_verbose)
            fhI = fhiq_list[self.QubitIndex][0, :, 0]
            fhQ = fhiq_list[self.QubitIndex][0, :, 1]
            fhfreqs = fhqspec.get_pulse_param('qubit_pulse', "freq", as_array=True)

        if self.fit_data:
            metric_freq = self.expt_config['fh_freqs'][self.QubitIndex]  # initial qubit freq estimate
            I_fit_fh, Q_fit_fh, largest_amp_curve_mean_fh, largest_amp_curve_fwhm_fh, fit_err_fh = fit_lorentzian_IQ(fhI, fhQ, fhfreqs, metric_freq)

        if self.save_figs:  # but plotting and saving the plots is optional
            if self.fit_data:
                plot_spec_results_individually(fhI, fhQ, fhfreqs, energy_transition="fh", title_start='', plot_fit=True,
                                               largest_amp_curve_mean=largest_amp_curve_mean_fh,
                                               largest_amp_curve_fwhm=largest_amp_curve_fwhm_fh, I_fit=I_fit_fh,
                                               Q_fit=Q_fit_fh,
                                               qubit_index=self.QubitIndex, config=self.config,
                                               outer_folder=self.outerFolder, expt_name=self.expt_name, fig_quality=100)

            else:
                plot_spec_results_individually(fhI, fhQ, fhfreqs, energy_transition="fh", title_start='', plot_fit=False,
                                               largest_amp_curve_mean=None,
                                               largest_amp_curve_fwhm=None, I_fit=None,
                                               Q_fit=None,
                                               qubit_index=self.QubitIndex, config=self.config,
                                               outer_folder=self.outerFolder, expt_name=self.expt_name,
                                               fig_quality=100)

        if self.fit_data:
            if return_fwhm:
                results_dictionary = {"fhI": fhI, "fhQ": fhQ, "fhfreqs": fhfreqs, "I_fit_fh": I_fit_fh,
                                      "Q_fit_fh": Q_fit_fh, "largest_amp_curve_mean_fh": largest_amp_curve_mean_fh,
                                      "largest_amp_curve_fwhm_fh": largest_amp_curve_fwhm_fh, "fit_err_fh": fit_err_fh}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
            else:
                results_dictionary = {"fhI": fhI, "fhQ": fhQ, "fhfreqs": fhfreqs, "I_fit_fh": I_fit_fh,
                                      "Q_fit_fh": Q_fit_fh, "largest_amp_curve_mean_fh": largest_amp_curve_mean_fh,
                                      "fit_err_fh": fit_err_fh}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
        else:
            results_dictionary = {"fhI": fhI, "fhQ": fhQ, "fhfreqs": fhfreqs}
            config_dictionary = {"config": self.config}
            return results_dictionary, config_dictionary
