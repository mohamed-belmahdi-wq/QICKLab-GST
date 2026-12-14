"""
ResStarkShiftSpecMeasurement.py

This checks to see how far the resonator strays as the continuous drive adjustments go deeper.

Dependencies:
    - BaseQubitExperiment, copy, hardware, numpy

Usage:
    Import the module and use the functions such as ResStarkShiftSpecMeasurement, run, stark_params_check as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

import numpy as np
import copy
from ..hardware.programs.ResStarkShiftSpectroscopyProgram import ResStarkShiftSpectroscopyProgram
from .BaseQubitExperiment import BaseQubitExperiment
class ResStarkShiftSpecMeasurement(BaseQubitExperiment):
    """
    Resonator-line Stark-shift spectroscopy. Applies a continuous Stark tone on the
    resonator drive line and sweeps its gain to observe how the qubit/resonator
    response changes. At each gain point, acquires raw I/Q, thresholded state
    assignments (shots), and averaged outcome probabilities. Useful for probing
    TLS signatures via resonator-driven Stark perturbations.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling ResStarkShiftSpecMeasurement.

    Note:
        - Requires `res_freq_stark` and `res_phase_stark` to be provided in
          `exp_config_entries_to_modify`; these are validated before running.

    run() returns:
        - I, Q (list[np.ndarray]): raw I/Q samples for each Stark gain (one array per gain).
        - P (list[np.ndarray]): averaged measurement outcomes at each gain.
        - shots (list[np.ndarray]): thresholded state assignments at each gain.
        - res_gain_sweep (np.ndarray): Stark gains swept across the experiment.
        - config (dict): experiment configuration used.
    """
    expt_name = "stark_shift_spec"
    required_exp_keys = []
    optional_exp_keys = []

    def run(self):
        allowed_expt_names = {"stark_shift_spec"}

        self.validate_expt_name(allowed_expt_names)

        self.stark_params_check()
        self.setup_additional_channel_mask(mask_config_name='stark_mask')

        I = []
        Q = []
        P = []
        shots = []

        res_gain_ge = np.array(copy.deepcopy(self.config['res_gain_ge']))
        res_gain_sweep = np.sqrt(np.linspace(self.config['start_gain'], self.config['end_gain'], self.config['gain_steps']))
        for g in res_gain_sweep:
            gain = np.array([round(g, 3)])
            self.config['res_gain_stark'] = np.concatenate((res_gain_ge, gain))
            prog = ResStarkShiftSpectroscopyProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=self.config['relax_delay'],
                                                 cfg=self.config)
            iq_list = prog.acquire(self.system_config['soc'], soft_avgs=self.config["rounds"],
                                   threshold=self.system_config['readout_cfg']["threshold"],
                                   angle=self.system_config['readout_cfg']["ro_phase"],
                                   progress=False)

            raw_0 = prog.get_raw() # I,Q data without normalizing to readout window, subtracting readout offset, or rotation/thresholding
            shots_0 = prog.get_shots() # state assignment from built in thresholding
            I.append(raw_0[self.QubitIndex][:,0][:,0])
            Q.append(raw_0[self.QubitIndex][:,0][:,1])
            shots.append(shots_0[self.QubitIndex][:,0])
            P.append(iq_list[self.QubitIndex][:,0])

        results_dictionary = {"I": I, "Q": Q, "P": P, "shots": shots, "res_gain_sweep": res_gain_sweep}
        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary

    def stark_params_check(self):
        """ This function is just checking that the user provided the two necessary params to run this experiment.
        If they didn't it throws an error"""

        exp_entries_to_modify = getattr(self, "exp_config_entries_to_modify", {}) or {}

        for k in ("res_freq_stark", "res_phase_stark"):
            v = exp_entries_to_modify.get(k)
            # Require a non-empty list; reject None, non-lists, and empty lists.
            if not isinstance(v, list) or len(v) == 0:
                raise ValueError(
                    f"You must pass non-empty LIST `{k}` in exp_config_entries_to_modify dict when initializing the ResStarkShiftSpecMeasurement class.")