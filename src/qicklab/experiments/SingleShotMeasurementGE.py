"""
SingleShotMeasurementGE.py

This controls getting your basic decision boundaries established to separate out g vs e classifications.

Dependencies:
    - BaseQubitExperiment, analysis, hardware

Usage:
    Import the module and use the functions such as SingleShotMeasurementGE, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..hardware.programs.SingleShotProgramE import SingleShotProgramE
from ..hardware.programs.SingleShotProgramG import SingleShotProgramG
from ..analysis.plotting.ssf_plotting import plot_single_shot, hist_ssf
from .BaseQubitExperiment import BaseQubitExperiment
class SingleShotMeasurementGE(BaseQubitExperiment):
    """
    Single-shot readout measurement for the |g>-->|e> qubit transition. All ground-state
    (|g>) data is acquired first, followed by excited-state (|e>) data. Between shots,
    the qubit is normally allowed to decay for a duration of ~10xT1 to ensure proper initialization
    in the ground state (this is set in relax_delay in the experiment config 'Readout_Optimization').
    The measurement acquires I/Q data for both states and utilizes the resulting distributions to evaluate
    state discrimination fidelity. Optionally plots the histograms.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling SingleShotMeasurementGE.

    Methods:
        - run(): Acquires single-shot I/Q data for |g> and |e> preparations, plots results
          if enabled, and returns readout fidelity, optimal rotation angle, raw data, and config.

    run() returns:
        - fid (float): estimated g-e readout fidelity.
        - angle (float): optimal rotation angle applied to I/Q plane for state discrimination.
        - iq_list_g (np.ndarray): single-shot I/Q samples with the qubit prepared in |g>.
        - iq_list_e (np.ndarray): single-shot I/Q samples with the qubit prepared in |e>.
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

        fid, angle = plot_single_shot(iq_list_g, iq_list_e, self.QubitIndex, self.round_num, self.outerFolder, verbose=self.verbose, logger=self.logger,
                                       config=self.config, save_figs=self.save_figs)
        results_dictionary = {"fid": fid, "angle": angle, "iq_list_g": iq_list_g, "iq_list_e": iq_list_e}
        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary

