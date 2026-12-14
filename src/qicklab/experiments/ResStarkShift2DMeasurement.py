"""
ResStarkShift2DMeasurement.py

This controls the experiment mapping resonator Stark shifts across different powers.

Dependencies:
    - BaseQubitExperiment, copy, hardware, numpy

Usage:
    Import the module and use the functions such as ResStarkShift2DMeasurement, run, stark_params_check as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

import numpy as np
import copy
from ..hardware.programs.ResStarkShift2DProgram import ResStarkShift2DProgram
from .BaseQubitExperiment import BaseQubitExperiment
class ResStarkShift2DMeasurement(BaseQubitExperiment):
    """
    Resonator-line Stark-shift mapping with a 2D sweep. Applies a continuous Stark tone on the
    resonator while sweeping the qubit drive frequency; repeats this for a range of Stark gains
    to map the induced AC Stark shift. Measures I/Q at each (qubit frequency, Stark gain) point
    to build a 2D dataset. Required Stark params are checked before running, and the mask is set
    to the active qubit.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling ResStarkShift2DMeasurement.

    Note:
        - Requires `res_freq_stark` and `res_phase_stark` to be provided in
          `exp_config_entries_to_modify`; these are validated before running.

    run() returns:
        - I, Q (list[np.ndarray]): lists of spectra (one per Stark gain) vs. qubit frequency.
        - qu_freq_sweep (np.ndarray): qubit frequencies used for each spectrum.
        - gain_sweep (np.ndarray): Stark gains applied across the 2D sweep.
        - config (dict): configuration used for this experiment.
    """
    expt_name = "res_stark_shift_2D"
    required_exp_keys = []
    optional_exp_keys = []

    def run(self):
        allowed_expt_names = {"res_stark_shift_2D"}

        self.validate_expt_name(allowed_expt_names)

        self.stark_params_check()

        self.setup_additional_channel_mask(mask_config_name='stark_mask')

        I = []
        Q = []
        res_gain_ge = copy.deepcopy(self.config['res_gain_ge'])
        gain_sweep = np.linspace(self.config['start_gain'], self.config['end_gain'], self.config['gain_steps'])
        for g in gain_sweep:
            gain = round(g, 3)
            self.config['stark_gain'] = np.concatenate((res_gain_ge, [gain]))  #readout pulse gain, stark tone gain
            prog = ResStarkShift2DProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay = 0.5, cfg=self.config)
            iq_list = prog.acquire(self.system_config['soc'], soft_avgs=self.exp_cfg["rounds"], progress=True) #check soft_avgs
            I.append(iq_list[self.QubitIndex][0,:,0])
            Q.append(iq_list[self.QubitIndex][0,:,1])

        qu_freq_sweep = prog.get_pulse_param('qubit_pulse', "freq", as_array=True)

        results_dictionary = {"I": I, "Q": Q, "qu_freq_sweep": qu_freq_sweep, "gain_sweep": gain_sweep}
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
                    f"You must pass non-empty LIST `{k}` in exp_config_entries_to_modify dict when initializing the ResStarkShift2DMeasurement class.")


