"""
BaseQubitExperiment.py

This is the underlying blueprint script that other experiments are built from. It handles data standardization.

Dependencies:
    - hardware, logging, numpy

Usage:
    Import the module and use the functions such as BaseQubitExperiment, build, run, set_opt_flags, validate_expt_name and others as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..hardware.build_state import all_qubit_state
import logging
import numpy as np

class BaseQubitExperiment:
    """
        Base class for QICK-based qubit experiments. Handles configuration assembly, logging, optional flag handling,
        and common utilities.

        Parameters (initialized here; subclasses inherit these and may override by passing new values when
        constructing the child class):
            - qubit_index (int): target qubit index.
            - number_of_qubits (int): total qubits in the system.
            - expt_name (str, optional): experiment name, used to select the corresponding experiment configuration (default "base").
            - list_of_all_qubits (list[int], optional): qubit list (default [0,..,5]). Must not contain more entries than number_of_qubits.
            - round_num (int, optional): round number during repeated measurements (default 0).
            - signal (str, optional): readout signal to prioritize ('I', 'Q' or 'None'; default is 'I').
            - save_figs (bool, optional): save plots (default False).
            - system_config (dict-like, optional): hardware/system configuration.
            - live_plot (bool, optional): enable live plotting (default False).
            - increase_qubit_reps (bool, optional): toggle per-qubit reps scaling (default False).
            - qubit_to_increase_reps_for (int, optional): qubit index to scale reps for.
            - multiply_qubit_reps_by (int, optional): reps multiplier (default 0, only goes into effect if increase_qubit_reps = True).
            - all_expt_configs (dict, optional): all experiment configurations. Selects relevant config based on the passed expt_name.
            - qick_verbose (bool, optional): verbose hardware output (default True).
            - outerfolder (str, optional): directory (path) for saved figures (default "documentation").
            - logger (logging.Logger, optional): logger (default: named logger).
            - verbose (bool, optional): print diagnostics (default True).
            - unmasking_resgain (bool, optional): if True, mask all but target qubit (default True).
            - fit_data (bool, optional): enable downstream fitting (default True).
            - exp_params (dict, optional): additional experiment parameters; checked against
              `required_exp_keys` and warned if not in `optional_exp_keys`.
            - exp_config_entries_to_modify (dict, optional): experiment config overrides.
            - sys_config_entries_to_modify (dict, optional): overrides applied into
              `system_config['readout_cfg']` or `system_config['qubit_cfg']`.

        Components of this class:
        build(): called during __init__. Builds the experiment by validating parameters, selecting the experiment config for
                 expt_name, applying masks and user overrides, generating per-qubit settings, optionally scaling reps, and
                 logging the final configuration.
        run(): subclasses override this abstract function to implement their corresponding measurement.
        set_opt_flags(*keys): returns booleans in the same order; True if the key is present in `optional_exp_keys`, else False.
        validate_expt_name(allowed_expt_names): ensures `expt_name` is a valid string and is among the allowed names.
        setup_mask(mask_config_name='stark_mask'): sets a mask excluding the active qubit. Default is 'stark_mask'.
        """
    expt_name = "base"
    outerFolder = "documentation"
    required_exp_keys = []
    optional_exp_keys = []

    list_of_all_qubits = [0, 1, 2, 3, 4, 5]
    round_num = 0
    signal = 'I'
    save_figs = False
    system_config = None
    live_plot = False
    increase_qubit_reps = False
    qubit_to_increase_reps_for = None
    multiply_qubit_reps_by = 0
    qick_verbose = True
    logger = None
    verbose = True
    unmasking_resgain = True
    all_expt_configs = None
    fit_data = True

    def __init__(self, qubit_index, number_of_qubits, expt_name=None, list_of_all_qubits=None, round_num=None,
                 signal=None, save_figs=None, system_config=None, live_plot=None,
                 increase_qubit_reps=None, qubit_to_increase_reps_for=None, multiply_qubit_reps_by=None, all_expt_configs = None,
                 qick_verbose=None, outerfolder=None, logger=None, verbose=None, unmasking_resgain = None, fit_data = None, exp_params={},
                 exp_config_entries_to_modify  = {}, sys_config_entries_to_modify  = {}):

        # Save the required arguments to the class
        self.QubitIndex = qubit_index
        self.number_of_qubits = number_of_qubits
        self.exp_config_entries_to_modify = exp_config_entries_to_modify
        self.sys_config_entries_to_modify = sys_config_entries_to_modify

        ## Save the optional/keyword arguments to the class using default values
        self.expt_name = expt_name if expt_name is not None else self.expt_name
        self.list_of_all_qubits = list_of_all_qubits if list_of_all_qubits is not None else self.list_of_all_qubits
        self.round_num = round_num if round_num is not None else self.round_num
        self.signal = signal if signal is not None else self.signal
        self.save_figs = save_figs if save_figs is not None else self.save_figs
        self.system_config = system_config if system_config is not None else self.system_config
        self.live_plot = live_plot if live_plot is not None else self.live_plot
        self.increase_qubit_reps = increase_qubit_reps if increase_qubit_reps is not None else self.increase_qubit_reps
        self.qubit_to_increase_reps_for = qubit_to_increase_reps_for if qubit_to_increase_reps_for is not None else self.qubit_to_increase_reps_for
        self.multiply_qubit_reps_by = multiply_qubit_reps_by if multiply_qubit_reps_by is not None else self.multiply_qubit_reps_by
        self.outerfolder = outerfolder if outerfolder is not None else self.outerFolder
        self.qick_verbose = qick_verbose if qick_verbose is not None else self.qick_verbose
        self.verbose = verbose if verbose is not None else self.verbose
        self.unmasking_resgain = unmasking_resgain if unmasking_resgain is not None else self.unmasking_resgain
        self.all_expt_configs = all_expt_configs if all_expt_configs is not None else self.all_expt_configs
        self.fit_data = fit_data if fit_data is not None else self.fit_data

        # These are derived quantities
        self.Qubit = 'Q' + str(self.QubitIndex)
        self.expt_name = getattr(self, "expt_name", "base_experiment")

        # Configure a log file to print things to
        self.logger = logger if logger is not None else logging.getLogger("custom_logger_for_rr_only")

        # Check the analysis params keys against the required keys
        for req_key in self.required_exp_keys:
            if req_key not in exp_params.keys():
                raise KeyError("ERROR: required keys not found in exp_params: " + ",".join(self.required_exp_keys))

        # Optional check for unused keys
        for exp_key in exp_params.keys():
            if exp_key not in self.optional_exp_keys:
                print("WARNING: unused key found in exp_params: ", exp_key)

                self.exp_params = exp_params
        self.build()

    def build(self):
        # Build the experiment
        if self.system_config is not None:
            # Note by using the default value as we have above, it will never be None

            self.exp_cfg = self.all_expt_configs[self.expt_name]

            # Unmasking feature
            if self.unmasking_resgain:
                self.exp_cfg["list_of_all_qubits"] = [self.QubitIndex]

            # Change exp config parameters specified by the user
            if self.exp_config_entries_to_modify:
                for key, value in self.exp_config_entries_to_modify.items():
                    if self.verbose:
                        print(f"Overriding exp config parameter to [{key!r}] = {value!r}")
                    self.exp_cfg[key] = value

            # Change sys config parameters specified by the user
            if self.sys_config_entries_to_modify:
                has_rc = hasattr(self.system_config, "readout_cfg") and isinstance(self.system_config['readout_cfg'], dict)
                has_qc = hasattr(self.system_config, "qubit_cfg") and isinstance(self.system_config['qubit_cfg'], dict)
                if not (has_rc or has_qc):
                    raise AttributeError("`experiment` must have a dict-like `readout_cfg` and `qubit_cfg`.")

                for key, value in self.sys_config_entries_to_modify.items():
                    if self.verbose:
                        print(f"Overriding sys config parameter [{key!r}] = {value!r}")
                    if has_rc and key in self.system_config['readout_cfg']:
                        self.system_config['readout_cfg'][key] = value
                    elif has_qc and key in self.system_config['qubit_cfg']:
                        self.system_config['qubit_cfg'][key] = value
                    else:
                        raise KeyError(f"Key {key!r} not found in system_config['readout_cfg'] or system_config['qubit_cfg']")

            # Generate the configuration dictionary
            self.q_config = all_qubit_state(self.system_config, self.number_of_qubits)
            self.config = {**self.q_config[self.Qubit], **self.exp_cfg}
            print(f'Q{self.QubitIndex + 1} {self.expt_name} configuration: ', self.config)

            # Handle increasing reps for a given qubit
            if self.increase_qubit_reps and self.QubitIndex == self.qubit_to_increase_reps_for:
                self.config["reps"] *= self.multiply_qubit_reps_by
                if self.verbose:
                    print(f"Increasing reps for {self.Qubit} by {self.multiply_qubit_reps_by} times")

            # Print and log some diagnostic text
            info_text = f'Q {self.QubitIndex + 1} Round {self.round_num} {self.expt_name} configuration: ', self.config
            if self.verbose: print(info_text)
            if self.logger is not None: self.logger.info(info_text)

            return self.config
        else:
            return None

    def run(self):
        allowed_expt_names = {"res_spec"} # ,"qubit_spec_ge"... etc
        self.validate_expt_name(allowed_expt_names)
        raise NotImplementedError("Subclasses must implement run()")
        results_dictionary = {} #I, Q, swept_values, t1_times, etc
        config_dictionary = {}
        return results_dictionary, config_dictionary

    def set_opt_flags(self, *keys):
        present = set(getattr(self, "optional_exp_keys", []) or [])
        return tuple(k in present for k in keys) # 'k in present' is a boolean: True if k is in the set, False otherwise.

    def validate_expt_name(self, allowed_expt_names):
        raw_name = self.expt_name
        if not isinstance(raw_name, str):
            raise ValueError("expt_name must be a string.")
        name = raw_name.strip().lower()
        if name not in allowed_expt_names:
            raise ValueError(
                f"You must pass a valid expt_name. Must be one of {sorted(allowed_expt_names)}.")

    def setup_additional_channel_mask(self, mask_config_name='stark_mask'):
        mask = np.arange(0, self.number_of_qubits + 1)
        mask = np.delete(mask, self.QubitIndex)
        self.exp_cfg[mask_config_name] = mask