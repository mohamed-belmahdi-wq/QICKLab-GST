"""
QubitSpectroscopyMeasurementEF.py

This coordinates all of the spectroscopy sweeps to locate your precise e-f transition frequency.

Dependencies:
    - BaseQubitExperiment, analysis, config, hardware

Usage:
    Import the module and use the functions such as QubitSpectroscopyMeasurementEF, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..config.ExperimentConfig import ef_freqs
from ..hardware.programs.PulseProbeSpectroscopyEFProgram import PulseProbeSpectroscopyEFProgram
from ..analysis.plotting.live_plotting import live_plotting_qspec
from ..analysis.plotting.qspec_plotting import plot_spec_results_individually
from ..analysis.fit_tools.fit_tools import fit_lorentzian_IQ
from .BaseQubitExperiment import BaseQubitExperiment
class QubitSpectroscopyMeasurementEF(BaseQubitExperiment):
    """
    Qubit spectroscopy measurement on the |e>-->|f> transition. Prepares the qubit in |e> with a pi pulse on |g>-->|e>,
    then sweeps probe frequency across the |e>-->|f> transition while measuring I/Q response. Optionally fits the
    spectrum to a Lorentzian to extract the resonance frequency and linewidth (FWHM). Results can also be plotted
    and saved.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling QubitSpectroscopyMeasurementEF.

    Optional flags (set via `set_opt_flags`):
        - return_fwhm (bool, default True): if True, includes the fitted FWHM in the returned values.

    run() returns:
        If fit_data=True and return_fwhm=True:
            - efI, efQ (np.ndarray): I and Q data across the frequency sweep.
            - effreqs (np.ndarray): probe frequencies used.
            - I_fit_ef, Q_fit_ef (np.ndarray): Lorentzian fit curves for I and Q.
            - largest_amp_curve_mean_ef (float): fitted resonance frequency.
            - largest_amp_curve_fwhm_ef (float): fitted linewidth (FWHM).
            - fit_err_ef (float): fit error.
            - config (dict): configuration used for this experiment.

        If fit_data=True and return_fwhm=False:
            - same as above, but without FWHM.

        If fit_data=False:
            - efI, efQ (np.ndarray), effreqs (np.ndarray), and config (dict).
    """

    expt_name = "qubit_spec_ef"
    required_exp_keys = []
    optional_exp_keys = ["return_fwhm"]

    def run(self):
        allowed_expt_names = {"qubit_spec_ef"}

        self.validate_expt_name(allowed_expt_names)

        return_fwhm, = self.set_opt_flags("return_fwhm") # do not erase the comma, this is to unpack the tuple
        efqspec = PulseProbeSpectroscopyEFProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=0.5, cfg=self.config)

        if self.live_plot:
            efI, efQ, effreqs = live_plotting_qspec(self.QubitIndex, efqspec, self.config, self.system_config, self.qick_verbose)
        else:
            efiq_list = efqspec.acquire(self.system_config['soc'], soft_avgs=self.exp_cfg["rounds"], progress=self.qick_verbose)
            efI = efiq_list[self.QubitIndex][0, :, 0]
            efQ = efiq_list[self.QubitIndex][0, :, 1]
            effreqs = efqspec.get_pulse_param('qubit_pulse', "freq", as_array=True)

        if self.fit_data:
            metric_freq = self.expt_config['ef_freqs'] [self.QubitIndex]  # initial qubit freq estimate
            I_fit_ef, Q_fit_ef, largest_amp_curve_mean_ef, largest_amp_curve_fwhm_ef, fit_err_ef = fit_lorentzian_IQ(efI, efQ, effreqs, metric_freq)

        if self.save_figs:  # but plotting and saving the plots is optional
            if self.fit_data:
                plot_spec_results_individually(efI, efQ, effreqs, energy_transition="ef", title_start='', plot_fit=True,
                                               largest_amp_curve_mean=largest_amp_curve_mean_ef,
                                               largest_amp_curve_fwhm=largest_amp_curve_fwhm_ef, I_fit=I_fit_ef, Q_fit=Q_fit_ef,
                                               qubit_index=self.QubitIndex, config=self.config,
                                               outer_folder=self.outerFolder, expt_name=self.expt_name, fig_quality=100)
            else:
                plot_spec_results_individually(efI, efQ, effreqs, energy_transition="ef", title_start='', plot_fit=False,
                                               largest_amp_curve_mean=None,
                                               largest_amp_curve_fwhm=None, I_fit=None,
                                               Q_fit=None,
                                               qubit_index=self.QubitIndex, config=self.config,
                                               outer_folder=self.outerFolder, expt_name=self.expt_name,
                                               fig_quality=100)

        if self.fit_data:
            if return_fwhm:
                results_dictionary = {"efI": efI, "efQ": efQ, "effreqs": effreqs, "I_fit_ef": I_fit_ef, "Q_fit_ef": Q_fit_ef, "largest_amp_curve_mean_ef": largest_amp_curve_mean_ef, "largest_amp_curve_fwhm_ef": largest_amp_curve_fwhm_ef, "fit_err_ef": fit_err_ef}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
            else:
                results_dictionary = {"efI": efI, "efQ": efQ, "effreqs": effreqs, "I_fit_ef": I_fit_ef, "Q_fit_ef": Q_fit_ef, "largest_amp_curve_mean_ef": largest_amp_curve_mean_ef, "fit_err_ef": fit_err_ef}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
        else:
            results_dictionary = {"efI": efI, "efQ": efQ, "effreqs": effreqs}
            config_dictionary = {"config": self.config}
            return results_dictionary, config_dictionary

