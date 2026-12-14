"""
ResGainFreqOffsetSweepMeasurementGE.py

This performs multidimensional surveys of frequency and gain. It maps read fidelities against changing conditions.

Dependencies:
    - BaseQubitExperiment, copy, hardware

Usage:
    Import the module and use the functions such as ResGainFreqOffsetSweepMeasurementGE, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

import copy
from .BaseQubitExperiment import BaseQubitExperiment
from ..hardware.experiments.SingleShotMeasurementGE import SingleShotMeasurementGE

class ResGainFreqOffsetSweepMeasurementGE(BaseQubitExperiment):
    """
    Readout optimization measurement for the |g>-->|e> transition. Sweeps resonator
    frequency offset and readout gain (resonator gain) over specified ranges, measures single-shot
    fidelities at each point, and returns the resulting fidelity map. Used to
    optimize resonator parameters for qubit readout.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling ResGainFreqOffsetSweepMeasurementGE.

    run(freq_range, gain_range, freq_steps, gain_steps, optimal_lengths) returns:
        - results (list[list[float]]): 2D array of measured fidelities, indexed as [frequency step][gain step].

    Parameters:
        - freq_range (tuple[float, float]): start and stop readout frequencies (resonator frequencies) for the sweep.
        - gain_range (tuple[float, float]): start and stop readout gains (resonator gains) for the sweep.
        - freq_steps (int): number of frequency points.
        - gain_steps (int): number of gain points.
        - optimal_lengths (list[int]): list of optimal readout lengths (per qubit index).
    """
    expt_name = "Readout_Optimization"
    required_exp_keys = []
    optional_exp_keys = []

    def run(self, freq_range, gain_range, freq_steps, gain_steps, optimal_lengths):
        allowed_expt_names = {"Readout_Optimization"}
        self.validate_expt_name(allowed_expt_names)

        freq_step_size = (freq_range[1] - freq_range[0]) / freq_steps
        gain_step_size = (gain_range[1] - gain_range[0]) / gain_steps
        results = []

        # Use the optimal readout length for the current qubit
        readout_length = optimal_lengths[self.QubitIndex]
        for freq_step in range(freq_steps):
            freq = freq_range[0] + freq_step * freq_step_size

            fid_results = []
            for gain_step in range(gain_steps):
                fresh_system_config = copy.deepcopy(self.system_config)
                gain = gain_range[0] + gain_step * gain_step_size

                # Update config with current gain and frequency values
                fresh_system_config.readout_cfg['res_freq_ge'][self.QubitIndex]= freq
                fresh_system_config.readout_cfg['res_length'] = readout_length  # Set the optimal readout length for the qubit

                res_gains = fresh_system_config.mask_gain_res(self.QubitIndex, gain, num_qubits=self.number_of_qubits)
                fresh_system_config.readout_cfg['res_gain_ge'] = res_gains

                # Initialize SingleShotMeasurementGE instance for fidelity calculation
                round_num = 0
                single_shot = SingleShotMeasurementGE(qubit_index = self.QubitIndex, number_of_qubits = self.number_of_qubits, expt_name = self.expt_name, list_of_all_qubits = self.list_of_all_qubits,
                                                      round_num = round_num, save_figs = self.save_figs, system_config=fresh_system_config, all_expt_configs = self.all_expt_configs, outerfolder = self.outerFolder,
                                                      unmasking_resgain = self.unmasking_resgain)

                fidelity, _, _, _, _ = single_shot.run()
                fid_results.append(fidelity)
                del fresh_system_config
                del single_shot

            results.append(fid_results)

        return results

def mask_gain_res(QUBIT_INDEX, IndexGain=1, num_qubits=6):
    """
    Create a per-qubit gain mask with a single nonzero entry.

    Parameters
    ----------
    QUBIT_INDEX : int
        Index of the qubit to activate (0-based). Must satisfy
        `0 <= QUBIT_INDEX < num_qubits` to have any effect.
    IndexGain : float or int, optional
        Gain value to assign to the selected qubit (default is 1).
    num_qubits : int, optional
        Total number of qubits (length of the mask). Defaults to 6.

    Returns
    -------
    list of int or float
        A list of length `num_qubits` where all entries are 0 except at
        `QUBIT_INDEX`, which is set to `IndexGain`. If `QUBIT_INDEX` is
        out of range, the returned list is all zeros.
    """
    filtered_gain_ge = [0] * num_qubits  # Initialize all gains to 0
    if 0 <= QUBIT_INDEX < num_qubits:  # Ensure index is in range
        filtered_gain_ge[QUBIT_INDEX] = IndexGain  # Set gain for the selected qubit
    return filtered_gain_ge