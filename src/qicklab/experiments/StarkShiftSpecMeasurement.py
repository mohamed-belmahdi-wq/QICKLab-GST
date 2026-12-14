"""
StarkShiftSpecMeasurement.py

This script manages an experiment dedicated to checking how the qubit tunes due to cavity photons.

Dependencies:
    - BaseQubitExperiment, hardware, numpy, qick

Usage:
    Import the module and use the functions such as StarkShiftSpecMeasurement, get_gain_sweep, run_with_python_loop, run, gain_to_freq as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

import numpy as np
from qick.asm_v2 import QickSweep1D
from ..hardware.programs.StarkShiftSpectroscopyProgram import StarkShiftSpectroscopyProgram
from .BaseQubitExperiment import BaseQubitExperiment
class StarkShiftSpecMeasurement(BaseQubitExperiment):
    """
    Qubit-line Stark-shift spectroscopy. Applies a continuous Stark tone on the
    qubit drive line and sweeps its gain to map AC Stark effects. The experiment
    acquires two contiguous gain sweeps: one at negative detuning and one at
    positive detuning (sign-flipped), then concatenates the data for a continuous
    view. At each gain point, returns raw I/Q, thresholded state assignments
    (shots), and averaged outcome probabilities. Used for calibrations and
    TLS hunting from the qubit's perspective.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling StarkShiftSpecMeasurement.

    Note:
        An alternative method `run_with_python_loop()` is provided, which performs the
        same measurement using an explicit Python-side loop over Stark gains instead
        of a QICK hardware sweep.

    run() returns:
        - I, Q (np.ndarray): raw I/Q samples concatenated over (negative, positive) detuning sweeps;
          first block corresponds to negative detuning, second to positive.
        - P (np.ndarray): averaged measurement outcomes concatenated in the same order.
        - shots (np.ndarray): thresholded state assignments concatenated in the same order.
        - gain_sweep (np.ndarray): Stark gains for the concatenated sweep (neg then pos detuning).
        - config (dict): experiment configuration used.
    """
    expt_name = "stark_shift_spec"
    required_exp_keys = []
    optional_exp_keys = []

    def get_gain_sweep(self):
        target_freq = np.linspace(0, self.config['max_shift'], num=self.config['steps'])
        alpha = self.config["anharmonicity"][self.qubitIndex]
        wq = self.config['qubit_freq_ge']
        detuning = self.config['detuning']
        c = self.config['duffing_constant']
        gain_sweep_pos = np.sqrt((2 * target_freq * (wq - detuning) * (alpha + wq - detuning)) / (alpha)) / c
        gain_sweep_neg = np.sqrt((2 * target_freq * (wq + detuning) * (alpha + wq + detuning)) / (alpha)) / c
        gain_sweep = np.array([gain_sweep_neg[::-1], gain_sweep_pos]).reshape([2 * self.config['steps'], 1])
        return gain_sweep

    def run_with_python_loop(self):
        I = []
        Q = []
        shots = []
        P = []

        gain_sweep = self.get_gain_sweep()

        count = 0
        for g in gain_sweep:
            if count == 150:
                self.config['detuning'] = self.config['detuning']*-1 #switch to positive detuning

            self.config['stark_gain'] = np.round(g,3)
            print(g)
            prog = StarkShiftSpectroscopyProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=self.config['relax_delay'],
                                                 cfg=self.config)

            iq_list = prog.acquire(self.system_config['soc'], soft_avgs=self.config["rounds"],
                                threshold=self.system_config['readout_cfg']["threshold"],
                                angle=self.system_config['readout_cfg']["ro_phase"],
                                progress=True)
            raw_0 = prog.get_raw()  # I,Q data without normalizing to readout window, subtracting readout offset, or rotation/thresholding
            shots_0 = prog.get_shots()  # state assignment from built in thresholding
            I.append(raw_0[self.QubitIndex][:,0,0])
            Q.append(raw_0[self.QubitIndex][:,0,1])
            shots.append(shots_0[self.QubitIndex][:,0])
            P.append(iq_list[self.QubitIndex][:,0])
            count +=1

    def run(self): # used to be called run_with_qick_sweep, had to change name to be compliant with parent class
        allowed_expt_names = {"stark_shift_spec"}

        self.validate_expt_name(allowed_expt_names)

        self.config['detuning'] = self.config['detuning'][self.QubitIndex]

        # run with negative detuning
        #self.config['stark_gain'] = QickSweep1D("gain_loop", -1 *self.config['end_gain'], self.config['start_gain'])
        self.config['stark_gain'] = QickSweep1D("gain_loop", self.config['start_gain'], self.config['end_gain'])
        prog_neg = StarkShiftSpectroscopyProgram(self.system_config['soccfg'], reps=self.config['reps'],
                                             final_delay=self.config['relax_delay'],
                                             cfg=self.config)
        iq_list = prog_neg.acquire(self.system_config['soc'], soft_avgs=self.config["rounds"],
                                 threshold=self.system_config['readout_cfg']["threshold"],
                                 angle=self.system_config['readout_cfg']["ro_phase"],
                                 progress=True)
        raw_0 = prog_neg.get_raw()  # I,Q data without normalizing to readout window, subtracting readout offset, or rotation/thresholding
        shots_0 = prog_neg.get_shots()  # state assignment from built in thresholding

        #flip all data for continuous frequency sweep format
        I_neg = np.flip(np.transpose(raw_0[self.QubitIndex][:,:,0,0]), axis=0)
        Q_neg = np.flip(np.transpose(raw_0[self.QubitIndex][:,:,0,1]), axis=0)
        shots_neg = np.flip(np.transpose(shots_0[self.QubitIndex][:,:,0]), axis=0)
        P_neg = np.flip(np.transpose(iq_list[self.QubitIndex][:,:,0]),axis=0)
        gain_sweep_neg = np.flip(prog_neg.get_pulse_param("stark_tone", "gain", as_array=True),axis=0)

        # run with positive detuning
        self.config['detuning'] = self.config['detuning'] * -1
        self.config['stark_gain'] = QickSweep1D("gain_loop", self.config["start_gain"], self.config["end_gain"])

        prog_pos = StarkShiftSpectroscopyProgram(self.system_config['soccfg'], reps=self.config['reps'],
                                             final_delay=self.config['relax_delay'],
                                             cfg=self.config)

        iq_list = prog_pos.acquire(self.system_config['soc'], soft_avgs=self.config["rounds"],
                               threshold=self.system_config['readout_cfg']["threshold"],
                               angle=self.system_config['readout_cfg']["ro_phase"],
                               progress=True)
        raw_0 = prog_pos.get_raw()  # I,Q data without normalizing to readout window, subtracting readout offset, or rotation/thresholding
        shots_0 = prog_pos.get_shots()  # state assignment from built in thresholding

        I_pos = np.transpose(raw_0[self.QubitIndex][:, :, 0, 0])
        Q_pos = np.transpose(raw_0[self.QubitIndex][:, :, 0, 1])
        shots_pos = np.transpose(shots_0[self.QubitIndex][:, :, 0])
        P_pos = np.transpose(iq_list[self.QubitIndex][:, :, 0])
        gain_sweep_pos = prog_pos.get_pulse_param("stark_tone", "gain", as_array=True)

        I = np.concatenate((I_neg, I_pos), axis=0)
        Q = np.concatenate((Q_neg, Q_pos), axis=0)
        shots = np.concatenate((shots_neg, shots_pos), axis=0)
        P = np.concatenate((P_neg, P_pos))
        gain_sweep = np.concatenate((gain_sweep_neg, gain_sweep_pos))

        results_dictionary = {"I": I, "Q": Q, "P": P, "shots": shots, "gain_sweep": gain_sweep}
        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary

    def gain_to_freq(self, gain_sweep):
        anharmonicity = self.config['anharmonicity']
        alpha = anharmonicity[self.QubitIndex]
        constants = self.config['duffing_constant']
        const = constants[self.QubitIndex]
        wq = self.config['qubit_freq_ge']
        ws = np.abs(self.config['detuning'])

        delta_wq_neg = const * (alpha * gain_sweep[0:self.config["gain_steps"]] ** 2) / (2 * (wq + ws) * (alpha + wq + ws))
        delta_wq_pos = const * (alpha * gain_sweep[self.config["gain_steps"]:] ** 2) / (2 * (wq - ws) * (alpha + wq - ws))
        delta_wq = np.concatenate((-1*delta_wq_neg, delta_wq_pos))
        return delta_wq