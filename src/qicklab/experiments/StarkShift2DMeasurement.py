"""
StarkShift2DMeasurement.py

This runs a 2D tuning sweep to map out the AC Stark shift. It verifies how power changes affect transition signals.

Dependencies:
    - BaseQubitExperiment, hardware, numpy

Usage:
    Import the module and use the functions such as StarkShift2DMeasurement, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

import numpy as np
from ..hardware.programs.StarkShift2DProgram import StarkShift2DProgram
from .BaseQubitExperiment import BaseQubitExperiment
class StarkShift2DMeasurement(BaseQubitExperiment):
    """
    Qubit-line Stark-shift mapping with a 2D sweep. Applies a continuous Stark tone on the
    qubit drive line while sweeping both the qubit drive frequency and the Stark gain to
    map the induced AC Stark shift. Collects I/Q data across the 2D grid to build a dataset
    of qubit frequency shifts as a function of Stark drive strength. An optional flag can
    enforce a positive-detuning convention.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling StarkShift2DMeasurement.

    Optional flags (set via `set_opt_flags`):
        - set_pos_detuning (bool): if True, enforces positive detuning by flipping frequency
          sweep sign conventions.

    run() returns:
        - I, Q (np.ndarray): 2D arrays of I/Q data vs. qubit frequency and Stark gain.
        - qu_freq_sweep (np.ndarray): qubit frequencies swept.
        - gain_sweep (np.ndarray): Stark gains swept.
        - config (dict): experiment configuration used.
    """
    expt_name = "stark_shift_2D"
    required_exp_keys = []
    optional_exp_keys = ["set_pos_detuning"]

    def run(self):
        allowed_expt_names = {"stark_shift_2D"}

        self.validate_expt_name(allowed_expt_names)

        set_pos_detuning, = self.set_opt_flags("set_pos_detuning")

        if set_pos_detuning is True:
            self.config['detuning'] = np.abs(self.config['detuning'][self.QubitIndex])
            self.config['start_freq'] = -1 * np.abs(self.config['max_freq'])
            self.config['end_freq'] = np.abs(self.config['min_freq'])
        else:
            self.config['detuning'] = -1 * np.abs(self.config['detuning'][self.QubitIndex])
            self.config['start_freq'] = -1 * np.abs(self.config['min_freq'])
            self.config['end_freq'] = np.abs(self.config['max_freq'])

        prog = StarkShift2DProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay = 0.5, cfg=self.config)
        iq_list = prog.acquire(self.system_config['soc'], soft_avgs=self.exp_cfg["rounds"], progress=True) #check soft_avgs
        I = iq_list[self.QubitIndex][0,:,:,0]
        Q = iq_list[self.QubitIndex][0,:,:,1]

        qu_freq_sweep = prog.get_pulse_param('qubit_pulse', "freq", as_array=True)
        gain_sweep = prog.get_pulse_param("stark_tone", "gain", as_array=True)

        results_dictionary = {"I": I, "Q": Q, "qu_freq_sweep": qu_freq_sweep, "gain_sweep": gain_sweep}
        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary
