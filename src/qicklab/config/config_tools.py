"""
config_tools.py

This reads JSON config files and turns them into Python dictionaries. It handles the setup of experiment parameters.

Dependencies:
    - hardware, json, os

Usage:
    Import the module and use the functions such as process_experiment_config, load_system_config, generic_config_generator as needed.

Theme of this file:
This file handles configuration objects. If you want to do analytical tracking, please go to src/qicklab/analysis. For plotting scripts, please go to src/qicklab/analysis/plotting.
"""

import json, os
from ..hardware.qick_tools import make_proxy

def process_experiment_config(cfg):
    """Fill per-qubit sweep values from VNA data.

    For each experiment block, replaces
    'qubit_start_offset_from_vna_val' / 'qubit_stop_offset_from_vna_val'
    with absolute per-qubit frequencies: VNA_qubit - offset(s).

    Args:
        cfg (dict): Measurement config containing 'VNA_qubit' and experiment blocks.

    Returns:
        dict: Updated config with per-qubit start/stop lists.

    Raises:
        ValueError: If an offset list length doesn't match number of qubits.
    """
    ## Get the found VNA values for the resonator and qubit
    vna_q = cfg["VNA_qubit"]
    # vna_res = cfg["VNA_res"]  ## resonator vals not used right now in any configs

    ## Get the length of each list corresponding to #qubits and #resonators
    n_q = len(vna_q)
    # n_res = len(vna_res)

    ## Go through each experiments dictionary
    for block in cfg.values():
        if isinstance(block, dict):

            ## Only start and stop rely on the qubit VNA values
            for which in ("start", "stop"):
                k = f"qubit_{which}_offset_from_vna_val"

                ## Find if it contains these keys
                if k in block:

                    ## Find the start and stop keys if they exist
                    off = block[k]

                    ## If the value associated with this key is not a list, make it one with the right length
                    if not isinstance(off, list):
                        off = [off] * n_q

                    ## Throw an error if it ended up with a different length for some reason
                    if len(off) != n_q:
                        raise ValueError(f"{k} must have length {n_q} (got {len(off)})")

                    ## Subtract the offset value from the vna value and redefine the block/keys value as this
                    block[k] = [v - o for v, o in zip(vna_q, off)]
    return cfg

def load_system_config(qick_type, DAC_attenuator1 = 10, DAC_attenuator2 = 15,
                       qubit_DAC_attenuator1 = 5, qubit_DAC_attenuator2 = 4, ADC_attenuator = 17,
                       config_path = '../../configs/system_config.json',
                       soc_cfg_path = '../../configs/soc_proxy_config.json'):
    """Load system JSONs, create QICK proxy, and set RF paths for 'box'.

    Args:
        qick_type (str): QICK platform identifier (e.g., 'board', 'box').
        DAC_attenuator1 (int): MIXMUXGEN DAC RF attenuator 1 (dB).
        DAC_attenuator2 (int): MIXMUXGEN DAC RF attenuator 2 (dB).
        qubit_DAC_attenuator1 (int): Qubit FSGEN DAC RF attenuator 1 (dB).
        qubit_DAC_attenuator2 (int): Qubit FSGEN DAC RF attenuator 2 (dB).
        ADC_attenuator (int): RO ADC RF attenuator (dB).
        config_path (str): Path to system_config.json.
        soc_cfg_path (str): Path to soc_proxy_config.json.

    Returns:
        dict: {'soc','soccfg','QUBIT_INDEX','hw_cfg','readout_cfg','qubit_cfg','channels'}.

    Raises:
        ValueError: If qick_type is empty.
        FileNotFoundError: If a config path is missing.
    """
    ## Make sure a QICK type is passed
    if not qick_type or not str(qick_type).strip():
        raise ValueError("Please pass a QICK name, like 'board' or 'box' ")

    ## Get the config file path
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"No config JSON found. Looked for: '{config_path}'. "
            f"Pass config_file='your_file.json' ")

    if not os.path.exists(soc_cfg_path):
        raise FileNotFoundError(
            f"No config JSON found. Looked for: '{soc_cfg_path}'. "
            f"Pass soc_cfg_path='your_file.json' ")

    ## Load JSON config
    with open(config_path, "r") as f:
        cfg = json.load(f)

    with open(soc_cfg_path, "r") as f:
        proxy_cfg = json.load(f)

    ## Make QICK proxy
    soc, soccfg = make_proxy(proxy_cfg=proxy_cfg)

    ## Grabbing channel information from the config
    CH = cfg["channels"]
    MIXMUXGEN_CH = CH["MIXMUXGEN_CH"]
    MUXRO_CH = CH["MUXRO_CH"]

    ## QICK box has extra things that need to be passed
    if 'box' in qick_type or 'BOX' in qick_type or 'Box' in qick_type:
        centers = cfg["centers"]

        ## Set filters
        soc.rfb_set_gen_filter(MIXMUXGEN_CH, fc=centers["res_center_freq"] / 1000, ftype="bandpass", bw=1.0)
        soc.rfb_set_gen_filter(CH["FSGEN_CH"], fc=centers["qubit_center_freq"] / 1000, ftype="bandpass", bw=1.6)
        ## RO filter on first RO channel
        soc.rfb_set_ro_filter(MUXRO_CH[0], fc=centers["res_center_freq"] / 1000, ftype="bandpass", bw=1.0)

        ## Set DAC and ADC RF attenuators
        soc.rfb_set_gen_rf(MIXMUXGEN_CH, DAC_attenuator1, DAC_attenuator2)
        soc.rfb_set_gen_rf(CH["FSGEN_CH"], qubit_DAC_attenuator1, qubit_DAC_attenuator2)
        soc.rfb_set_ro_rf(MUXRO_CH[0], ADC_attenuator)

    ## Return everything in a dictionary
    return {"soc": soc, "soccfg": soccfg, "QUBIT_INDEX": cfg["QUBIT_INDEX"],
            "hw_cfg": cfg["hw_cfg"], "readout_cfg": cfg["readout_cfg"], "qubit_cfg": cfg["qubit_cfg"],
            "channels": cfg["channels"]}

import os, json

def generic_config_generator(config_type, num_qubits, save_config_dir='../../configs/'):
    """Write a minimal JSON template for measurement or system configs.

    Args:
        config_type (str): 'measurement' or 'system'.
        num_qubits (int): Number of qubits to size arrays/lists.
        save_config_dir (str): Directory to write the file(s).

    Returns:
        dict: The generated configuration (also written to disk).
    """
    if config_type == 'measurement':
        save_as = os.path.join(save_config_dir, 'generic_measurement_config.json')
    elif config_type == 'system':
        save_as = os.path.join(save_config_dir, 'generic_system_config.json')
    else:
        print("Please pass 'measurement' or 'system' as config type")
        return

    os.makedirs(save_config_dir, exist_ok=True)

    if config_type == 'measurement':
        cfg = {
            "expt_cfg": {
                "tot_num_of_qubits": num_qubits,
                "VNA_res": [0.0] * num_qubits,
                "VNA_qubit": [0.0] * num_qubits,
                "tof": {"reps": 0, "soft_avgs": 0, "relax_delay": 0},
                "res_spec": {"reps": 0, "rounds": 0, "start": 0.0, "step_size": 0.0, "steps": 0, "relax_delay": 0},
                "qubit_spec_ge": {"reps": 0, "rounds": 0, "qubit_start_offset_from_vna_val": 0.0, "qubit_stop_offset_from_vna_val": 0.0, "steps": 0, "relax_delay": 0},
                "bias_qubit_spec_ge": {"reps": 0, "rounds": 0, "qubit_start_offset_from_vna_val": 0.0, "qubit_stop_offset_from_vna_val": 0.0, "steps": 0, "relax_delay": 0},
                "power_rabi_ge": {"reps": 0, "rounds": 0, "start": [0.0] * num_qubits, "stop": [0.0] * num_qubits, "steps": 0, "relax_delay": 0},
                "T1_ge": {"reps": 0, "rounds": 0, "start": [0.0] * num_qubits, "stop": [0] * num_qubits, "steps": 0, "relax_delay": 0, "wait_time": 0.0},
                "Ramsey_ge": {"reps": 0, "rounds": 0, "start": [0.0] * num_qubits, "stop": [0] * num_qubits, "steps": 0, "ramsey_freq": 0.0, "relax_delay": 0, "wait_time": 0.0},
                "SpinEcho_ge": {"reps": 0, "rounds": 0, "start": [0.0] * num_qubits, "stop": [0] * num_qubits, "steps": 0, "ramsey_freq": 0.0, "relax_delay": 0, "wait_time": 0.0},
                "res_spec_ef": {"reps": 0, "rounds": 0, "start": [0] * num_qubits, "stop": [0] * num_qubits, "steps": 0, "relax_delay": 0},
                "qubit_spec_ef": {"reps": 0, "rounds": 0, "start": [0] * num_qubits, "stop": [0] * num_qubits, "steps": 0, "relax_delay": 0},
                "qubit_temp": {"reps": 0, "rounds": 0, "start": [0.0] * num_qubits, "expts": [0] * num_qubits, "step": 0.0, "relax_delay": 0},
                "power_rabi_ef": {"reps": 0, "rounds": 0, "start": [0.0] * num_qubits, "stop": [0.0] * num_qubits, "steps": 0, "relax_delay": 0},
                "Ramsey_ef": {"reps": 0, "rounds": 0, "start": [0.0] * num_qubits, "stop": [0] * num_qubits, "steps": 0, "ramsey_freq": 0.0, "relax_delay": 0, "wait_time": 0.0},
                "Readout_Optimization": {"steps": 0, "rounds": 0, "gain_start": [0] * num_qubits, "gain_stop": [0] * num_qubits, "gain_step": 0.0, "freq_start": [0.0] * num_qubits, "freq_stop": [0.0] * num_qubits, "freq_step": 0.0, "relax_delay": 0}
            }
        }

    elif config_type == 'system':
        muxro_ch = list(range(num_qubits))  # generic channel indices [0..N-1]

        cfg = {"channels": {"FSGEN_CH": 0, "FSGEN_AMPL_CH": 0, "MIXMUXGEN_CH": 0, "MUXRO_CH": muxro_ch},
            "centers": {"qubit_center_freq": 0, "res_center_freq": 0},
            "QUBIT_INDEX": 0,
            "hw_cfg": {"qubit_ch": [0] * num_qubits, "qubit_ampl_ch": [0] * num_qubits, "res_ch": [0] * num_qubits,
            "qubit_ch_ef": [0] * num_qubits, "nqz_qubit": 0, "nqz_res": 0, "ro_ch": [muxro_ch for _ in range(num_qubits)],
            "list_of_all_qubits": list(range(num_qubits))},
            "readout_cfg": {"trig_time": 0.0, "mixer_freq": 0, "res_freq_ge": [0.0] * num_qubits, "res_gain_ge": [0.0] * num_qubits,
            "res_freq_ef": [0.0] * num_qubits, "res_gain_ef": [0.0] * num_qubits, "res_freq_fh": [0.0] * num_qubits,
            "res_gain_fh": [0.0] * num_qubits, "res_length": 0.0, "res_phase": [0.0] * num_qubits, "ro_phase": [0.0] * num_qubits,
            "threshold": [0.0] * num_qubits, "res_ring_up_time": 0, "threshold1": 0, "threshold2": 0},
            "qubit_cfg": { "qubit_freq_ge": [0.0] * num_qubits, "qubit_freq_chevron_detuned_ge": [0.0] * num_qubits,
            "qubit_freq_ge_starked": [0.0] * num_qubits, "fwhm_w01_starked": None, "fwhm_w01": None, "qubit_gain_ge": [0.0] * num_qubits,
            "qubit_ampl_gain_ge": [0.0] * num_qubits, "qubit_pi_len": 0.0, "qubit_length_ge": 0, "qubit_freq_ef": [0.0] * num_qubits,
            "qubit_freq_fh": [0.0] * num_qubits, "qubit_freq_ftores": [0.0] * num_qubits, "qubit_gain_ef": [0.0] * num_qubits,
            "qubit_gain_fh": [0.0] * num_qubits, "qubit_gain_ftores": [0.0] * num_qubits, "qubit_length_ef": 0,
            "qubit_length_ftores": [0] * num_qubits, "qubit_phase": 0, "sigma_ampl": [0.0] * num_qubits,
            "sigma": [0.0] * num_qubits, "sigma_ef": [0.0] * num_qubits, "pi_amp": [0.0] * num_qubits, "pi_amp_ampl": [0.0] * num_qubits,
            "pi_ef_amp": [0.0] * num_qubits, "qubit_mixer_freq": 0}}

    with open(save_as, 'w') as f:
        json.dump(cfg, f, indent=2)
    return cfg
