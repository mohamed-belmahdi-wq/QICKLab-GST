"""
SingleShotMeasurementGEF.py

This calibration experiment calculates the boundary locations between g, e, and f states.

Dependencies:
    - BaseQubitExperiment, analysis, hardware

Usage:
    Import the module and use the functions such as SingleShotMeasurementGEF, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..hardware.programs.SingleShotProgramF import SingleShotProgramF
from ..hardware.programs.SingleShotProgramE import SingleShotProgramE
from ..hardware.programs.SingleShotProgramG import SingleShotProgramG
from ..analysis.plotting.ssf_plotting import plot_single_shot_gef, hist_ssf_gef
from .BaseQubitExperiment import BaseQubitExperiment
class SingleShotMeasurementGEF(BaseQubitExperiment):
    """
    Single-shot readout measurement for the |g>, |e>, and |f> qubit states. All ground-state
    (|g>) data is acquired first, followed by |e> and then |f>. Between shots, the qubit is
    normally allowed to decay for a duration of ~10xT1 to ensure proper initialization in the ground
    state (this is set in relax_delay in the experiment config 'Readout_Optimization'). The measurement
    acquires I/Q data for all three states and utilizes the resulting distributions to evaluate state
    discrimination fidelities. Optionally plots the histograms.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling SingleShotMeasurementGEF.

    Methods:
        - run(): Acquires single-shot I/Q data for |g>, |e>, and |f> preparations, plots results
          if enabled, and returns readout fidelities, optimal rotation angles, raw data, and config.

    run() returns:
        - fid_ge (float): estimated |g>-|e> readout fidelity.
        - fid_ef (float): estimated |e>-|f> readout fidelity.
        - theta_ge (float): optimal rotation angle in I/Q plane for |g>-|e> discrimination.
        - theta_ef (float): optimal rotation angle in I/Q plane for |e>-|f> discrimination.
        - iq_list_g (np.ndarray): single-shot I/Q samples with the qubit prepared in |g>.
        - iq_list_e (np.ndarray): single-shot I/Q samples with the qubit prepared in |e>.
        - iq_list_f (np.ndarray): single-shot I/Q samples with the qubit prepared in |f>.
        - config (dict): experiment configuration used.
    """
    expt_name = "Readout_Optimization"
    required_exp_keys = []
    optional_exp_keys = []

    def run(self):
        allowed_expt_names = {"Readout_Optimization"}

        self.validate_expt_name(allowed_expt_names)

        ssp_g = SingleShotProgramG(self.system_config['soccfg'], reps=1, final_delay=self.config['relax_delay'], cfg=self.config)
        iq_list_g = ssp_g.acquire(self.system_config['soc'], soft_avgs=1, progress=True)

        ssp_e = SingleShotProgramE(self.system_config['soccfg'], reps=1, final_delay=self.config['relax_delay'], cfg=self.config)
        iq_list_e = ssp_e.acquire(self.system_config['soc'], soft_avgs=1, progress=True)

        ssp_f = SingleShotProgramF(self.system_config['soccfg'], reps=1, final_delay=self.config['relax_delay'], cfg=self.config)
        iq_list_f = ssp_f.acquire(self.system_config['soc'], soft_avgs=1, progress=True)

        fid_ge, fid_ef, theta_ge, theta_ef  = plot_single_shot_gef(iq_list_g, iq_list_e, iq_list_f, self.QubitIndex, self.outerFolder,
                                            self.round_num, verbose=self.verbose, logger=self.logger, config=self.config, save_figs=self.save_figs)
        results_dictionary = {"fid_ge": fid_ge, "fid_ef": fid_ef, "theta_ge": theta_ge, "theta_ef": theta_ef,
                              "iq_list_g": iq_list_g, "iq_list_e": iq_list_e, "iq_list_f": iq_list_f}
        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary


