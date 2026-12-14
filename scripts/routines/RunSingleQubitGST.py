"""
RunSingleQubitGST.py

Run single-qubit gate set tomography on Quiet.
"""

import json
from datetime import datetime
import pygsti
import numpy as np
from pathlib import Path

from qicklab.config.config_tools import (
    load_system_config,
    process_experiment_config,
)

from qicklab.experiments.SingleQubitGSTMeasurement import SingleQubitGSTMeasurement
from qicklab.analysis.SingleQubitGSTAnalysis import SingleQubitGSTAnalysis


# GST parameters
QubitIndex = 0

idle_delay = 0.1
shots = 1000

max_max_length = 256
fpr = False
lite = True
germs = None

gst_modes = ("full TP", "CPTPLND", "Target")


# QICKLab configuration
qicklab_root = Path(__file__).resolve().parents[2]
quiet_dir = qicklab_root / "configs" / "QUIET"

with open(quiet_dir / "measurement_config.json") as f:
    expt_cfg_unprocessed = json.load(f)["expt_cfg"]

number_of_qubits = expt_cfg_unprocessed["tot_num_of_qubits"]

expt_cfg = process_experiment_config(
    expt_cfg_unprocessed
)


# Load Quiet hardware configuration
system_config = load_system_config(
    "Box",
    DAC_attenuator1=5,
    DAC_attenuator2=10,
    ADC_attenuator=10,
    config_path=str(quiet_dir / "system_config.json"),
    soc_cfg_path=str(quiet_dir / "soc_proxy_config.json"),
)




# GST measurement
measurement = SingleQubitGSTMeasurement(
    QubitIndex,
    number_of_qubits,
    system_config=system_config,
    all_expt_configs=expt_cfg,
    verbose=False,
)

# Create a unique directory before starting measurement.
results_root = Path(__file__).resolve().parent / "GST_Results"
run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_Q{QubitIndex}"
save_dir = results_root / run_name
save_dir.mkdir(parents=True, exist_ok=False)
print("Results directory:", save_dir)

# Save the actual resolved experiment configuration and GST settings.
def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported configuration value: {type(value).__name__}")

with (save_dir / "Configuration.json").open("w") as f:
    json.dump({
        "QubitIndex": QubitIndex,
        "idle_delay": idle_delay,
        "shots": shots,
        "max_max_length": max_max_length,
        "fpr": fpr,
        "lite": lite,
        "germs": None if germs is None else [str(germ) for germ in germs],
        "gst_modes": gst_modes,
        "DAC_attenuator1": 5,
        "DAC_attenuator2": 10,
        "ADC_attenuator": 10,
        "qubit_DAC_attenuator1": 5,
        "qubit_DAC_attenuator2": 4,
        "experiment_config": measurement.config,
    }, f, indent=2, default=json_value)

gst_results = measurement.run(
    idle_delay=idle_delay,
    shots=shots,
    max_max_length=max_max_length,
    fpr=fpr,
    lite=lite,
    germs=germs,
)

# Save raw selected-qubit I/Q measurements before analysis.
np.savez_compressed(
    save_dir / "GST_RawIQ.npz",
    circuits=np.array([str(r["circuit"]) for r in gst_results["results"]]),
    I=np.stack([r["I"] for r in gst_results["results"]]),
    Q=np.stack([r["Q"] for r in gst_results["results"]]),
)
gst_results["design"].write(str(save_dir / "GST_Design"))
print("Raw GST I/Q measurements saved.")

# SSF references, LabSuite histogram, classification and pyGSTi fitting.
analysis = SingleQubitGSTAnalysis(QubitIndex=QubitIndex)
results = analysis.calibrate_and_classify(
    ssf_references=measurement.acquire_ssf_references(),
    config=measurement.config,
    gst_results=gst_results,
    save_dir=save_dir,
)

# Save the readout calibration and counts before fitting, in case the fit fails.
np.savez_compressed(save_dir / "GST_SSF.npz", **results["ssf"])
np.savez_compressed(
    save_dir / "GST_Counts.npz",
    circuits=np.array([str(r["circuit"]) for r in results["gst"]]),
    counts_0=np.array([r["counts"]["0"] for r in results["gst"]]),
    counts_1=np.array([r["counts"]["1"] for r in results["gst"]]),
)
# Save rotated GST I/Q and individual classified shots before fitting.
np.savez_compressed(
    save_dir / "GST_ClassifiedIQ.npz",
    circuits=np.array([str(r["circuit"]) for r in results["gst"]]),
    I_rotated=np.stack([r["I_rotated"] for r in results["gst"]]),
    Q_rotated=np.stack([r["Q_rotated"] for r in results["gst"]]),
    states=np.stack([r["states"] for r in results["gst"]]),
)
print("SSF fidelity (LabSuite convention):", results["ssf"]["fidelity"])

# Run the existing GST fitting method with the same model choices.
pygsti_results = analysis.run_pygsti_analysis(
    gst_results["design"], results["gst"], gst_modes
)

# Save the complete native results before constructing the report.
pygsti_results.write(str(save_dir / "Saved_pyGSTi_Results"))
print("Complete pyGSTi results saved.")

# pyGSTi generates its own standard interactive report and opens the browser.
report_dir = save_dir / "GST_Report"
report = pygsti.report.construct_standard_report(
    pygsti_results, title=f"Single-Qubit GST — Q{QubitIndex}", verbosity=1
)
report.write_html(str(report_dir), auto_open=True)
print("GST report saved in:", report_dir)
