"""
RunSingleQubitGSTRender.py

Render GST circuit I/Q signals on Quiet.
"""

import json
from pathlib import Path

from qicklab.config.config_tools import (
    load_system_config,
    process_experiment_config,
)

from qicklab.datahandling.datafile_tools import save_to_h5
from qicklab.experiments.SingleQubitGSTRender import SingleQubitGSTRender


# GST rendering parameters
QubitIndex = 0

idle_delay = 0.1
shots = 1

max_max_length = 1
fpr = False
lite = True
germs = None


# Load Quiet's existing configurations
expt_cfg_unprocessed = json.loads(
    Path('../../configs/QUIET/measurement_config.json').read_text()
)['expt_cfg']

expt_cfg = process_experiment_config(expt_cfg_unprocessed)

number_of_qubits = expt_cfg_unprocessed["tot_num_of_qubits"]


system_config = load_system_config(
    "Box",
    DAC_attenuator1=5,
    DAC_attenuator2=10,
    ADC_attenuator=10,
    config_path='../../configs/QUIET/system_config.json',
    soc_cfg_path='../../configs/QUIET/soc_proxy_config.json',
)


# Initialize the renderer using QICKLab's experiment infrastructure
renderer = SingleQubitGSTRender(
    QubitIndex,
    number_of_qubits,
    system_config=system_config,
    all_expt_configs=expt_cfg,
    verbose=False,
)


# Render GST circuits
results_dictionary, config_dictionary = renderer.run(
    idle_delay=idle_delay,
    shots=shots,
    max_max_length=max_max_length,
    fpr=fpr,
    lite=lite,
    germs=germs
)

# Save the rendered GST waveforms.
data = {
    QubitIndex: {
        "I": results_dictionary["I"],
        "Q": results_dictionary["Q"],
        "t": results_dictionary["t"],
        "circuits": [c.encode("utf-8") for c in results_dictionary["circuits"]],
        "Syst Config": json.dumps(config_dictionary).encode("utf-8"),
        "Exp Config": json.dumps({
            "idle_delay": idle_delay,
            "shots": shots,
            "max_max_length": max_max_length,
            "fpr": fpr,
            "lite": lite,
            "germs": None if germs is None else [str(g) for g in germs],
        }).encode("utf-8"),
    }
}

filename = save_to_h5(data, "GST_Render_Results", "GST_Render", 0, 1)
print("Saved rendering data:", filename)
