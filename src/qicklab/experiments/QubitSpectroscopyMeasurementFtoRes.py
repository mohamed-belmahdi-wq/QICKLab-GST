"""
QubitSpectroscopyMeasurementFtoRes.py

This runs automated sweeps to probe the transition from the f state into a resonator mode. It maps those specialized interactions.

Dependencies:
    - BaseQubitExperiment, analysis, config, hardware

Usage:
    Import the module and use the functions such as QubitSpectroscopyMeasurementFtoRes, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..config.ExperimentConfig import ftoRes
from ..hardware.programs.PulseProbeSpectroscopyProgramFtoRes import PulseProbeSpectroscopyProgramFtoRes
from ..analysis.plotting.live_plotting import live_plotting_qspec
from ..analysis.plotting.qspec_plotting import plot_spec_results_individually
from .BaseQubitExperiment import BaseQubitExperiment
from ..analysis.fit_tools.fit_tools import fit_lorentzian_IQ

class QubitSpectroscopyMeasurementFtoRes(BaseQubitExperiment):
    """
    Qubit spectroscopy on the |f>-->resonator transition. Prepares the qubit in |f>
    (via pi pulses on |g>-->|e> and |e>-->|f> in the underlying program), then sweeps probe
    frequency across the f-->res transition while measuring I/Q response. Optionally fits
    the spectrum to a Lorentzian to extract resonance frequency and linewidth (FWHM).
    Results can be plotted and saved.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling QubitSpectroscopyMeasurementFtoRes.

    Optional flags (set via `set_opt_flags`):
        - return_fwhm (bool, default True): if True, includes the fitted FWHM in the returned values.

    run() returns:
        If fit_data=True and return_fwhm=True:
            - ftoresI, ftoresQ (np.ndarray): I and Q data across the frequency sweep.
            - ftoresfreqs (np.ndarray): probe frequencies used.
            - config (dict): configuration used for this experiment.
            - ftoresI_fit, ftoresQ_fit (np.ndarray): Lorentzian fit curves for I and Q.
            - largest_amp_curve_mean (float): fitted resonance frequency.
            - largest_amp_curve_fwhm (float): fitted linewidth (FWHM).

        If fit_data=True and return_fwhm=False:
            - ftoresI, ftoresQ (np.ndarray)
            - ftoresfreqs (np.ndarray)
            - config (dict)
            - ftoresI_fit, ftoresQ_fit (np.ndarray)
            - largest_amp_curve_mean (float)

        If fit_data=False:
            - ftoresI, ftoresQ (np.ndarray), ftoresfreqs (np.ndarray), config (dict).
    """
    expt_name = "qubit_spec_ftores"
    required_exp_keys = []
    optional_exp_keys = ["return_fwhm"]

    def run(self):
        allowed_expt_names = {"qubit_spec_ftores"}

        self.validate_expt_name(allowed_expt_names)

        return_fwhm, = self.set_opt_flags("return_fwhm") # do not erase the comma, this is to unpack the tuple

        ftoresqspec = PulseProbeSpectroscopyProgramFtoRes(self.system_config['soccfg'], reps=self.config['reps'], final_delay=0.5, cfg=self.config)

        if self.live_plot:
            ftoresI, ftoresQ, ftoresfreqs = live_plotting_qspec(self.QubitIndex, ftoresqspec, self.config, self.system_config, self.qick_verbose)
        else:
            ftoresiq_list = ftoresqspec.acquire(self.system_config['soc'], soft_avgs=self.exp_cfg["rounds"], progress=self.qick_verbose)
            ftoresI = ftoresiq_list[self.QubitIndex][0, :, 0]
            ftoresQ = ftoresiq_list[self.QubitIndex][0, :, 1]
            ftoresfreqs = ftoresqspec.get_pulse_param('qubit_pulse', "freq", as_array=True)

        if self.fit_data:
            metric_freq = self.expt_config['ftoRes'][self.QubitIndex]  # initial freq estimate, unsure if this is appropriate for this exp
            ftoresI_fit, ftoresQ_fit, largest_amp_curve_mean, largest_amp_curve_fwhm, fit_err = fit_lorentzian_IQ(ftoresI, ftoresQ, ftoresfreqs, metric_freq)

        if self.save_figs:  # but plotting and saving the plots is optional
            if self.fit_data:
                plot_spec_results_individually(ftoresI, ftoresQ, ftoresfreqs, energy_transition = "ftores", title_start='', plot_fit=True,
                                                                                      largest_amp_curve_mean=largest_amp_curve_mean,
                                                                                      largest_amp_curve_fwhm=largest_amp_curve_fwhm, I_fit=ftoresI_fit,
                                                                                      Q_fit=ftoresQ_fit, qubit_index=self.QubitIndex,
                                                                                      config=self.config,
                                                                                      outer_folder=self.outerFolder,
                                                                                      expt_name=self.expt_name,
                                                                                      fig_quality=100)
            else:
                plot_spec_results_individually(ftoresI, ftoresQ, ftoresfreqs, energy_transition="ftores",
                                               title_start='', plot_fit=False,
                                               largest_amp_curve_mean=None,
                                               largest_amp_curve_fwhm=None, I_fit=None,
                                               Q_fit=None, qubit_index=self.QubitIndex,
                                               config=self.config,
                                               outer_folder=self.outerFolder,
                                               expt_name=self.expt_name,
                                               fig_quality=100)

        if self.fit_data:
            if return_fwhm:
                results_dictionary = {"ftoresI": ftoresI, "ftoresQ": ftoresQ, "ftoresfreqs": ftoresfreqs,
                                      "ftoresI_fit": ftoresI_fit, "ftoresQ_fit": ftoresQ_fit,
                                      "largest_amp_curve_mean": largest_amp_curve_mean,
                                      "largest_amp_curve_fwhm": largest_amp_curve_fwhm}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
            else:
                results_dictionary = {"ftoresI": ftoresI, "ftoresQ": ftoresQ, "ftoresfreqs": ftoresfreqs,
                                      "ftoresI_fit": ftoresI_fit, "ftoresQ_fit": ftoresQ_fit,
                                      "largest_amp_curve_mean": largest_amp_curve_mean}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
        else:
            results_dictionary = {"ftoresI": ftoresI, "ftoresQ": ftoresQ, "ftoresfreqs": ftoresfreqs}
            config_dictionary = {"config": self.config}
            return results_dictionary, config_dictionary
