# Experiments Folder

## File Conventions
- **Docstrings**: Add NumPy-style docstrings to every new class/function (what it does, parameters, returns).
- **README updates**: When adding a new experiment, add a one-line bullet below describing the measurement.
- **Base class**: All classes here inherit from `BaseQubitExperiment`.
- **__init__.py**: Don't forget to add your file to the `__init__.py` file so your definitions can be used outside of this folder.
- **Class structure**: Please follow the 'Common Class Structure' guidelines below when adding a new class. Other definitions can be added as well, but if its a definition that can be used by many classes that inherit from 'BaseQubitExperiment', please add the definition to the parent class 'BaseQubitExperiment' rather than the child class. 

## Common Class Structure
Each measurement class follows the same pattern, and contains the following:
1. **Imports** a matching low-level *Program* (from `qicklab.hardware.programs`), optional **live plotting**, **offline plotting**, and a **fit** routine.
2. **Inherits** from `BaseQubitExperiment`; sets `expt_name`, `required_exp_keys`, `optional_exp_keys`.
3. **run():**
   - Validates `expt_name` and reads optional flags via `set_opt_flags` (e.g., `thresholding`).
   - Instantiates the Program with `system_config['soccfg']` and `config`.
   - **Acquires data** either with live plotting or direct `acquire(...)` (supports thresholded readout).
   - **Optionally fits** data (e.g., T1/T2 fits) and **optionally saves plots**.
   - **Returns** two dicts: results (e.g., estimates, errors, I/Q arrays, swept axis) and the used config.

## Folder Contents
High-level experiments (wrapping the low-level Programs) include:

- `AmplitudeRabiMeasurementGE` -- Rabi **amplitude** sweep on **g<-->e**.
- `AmplitudeRabiMeasurementEF` -- Rabi **amplitude** sweep on **e<-->f**.
- `AmplitudeRabiMeasurementFH` -- Rabi **amplitude** sweep on **f<-->h**.
- `AmplitudeRabiMeasurementFtoRes` -- Rabi **amplitude** drive from **f**, probe via **resonator** response.

- `LengthRabiMeasurement` -- Rabi **pulse-length** sweep (typically on **g<-->e**).

- `QubitSpectroscopyMeasurementGE` -- Qubit spectroscopy of **g<-->e** (frequency sweep).
- `QubitSpectroscopyMeasurementEF` -- Qubit spectroscopy of **e<-->f**.
- `QubitSpectroscopyMeasurementFH` -- Qubit spectroscopy of **f<-->h**.
- `QubitSpectroscopyMeasurementFtoRes` -- Drive **f**, read out via **resonator** (spectroscopy-style).

- `BiasQubitSpectroscopyMeasurement` -- Qubit spectroscopy vs **bias** parameter (e.g., DC flux/voltage).

- `StarkShiftSpecMeasurement` -- **Stark shift** spectroscopy (1D sweep).
- `StarkShift2DMeasurement` -- **Stark shift** mapping vs two controls (2D).
- `ResStarkShiftSpecMeasurement` -- **Resonator** Stark shift spectroscopy.
- `ResStarkShift2DMeasurement` -- **Resonator** Stark shift 2D mapping.

- `T1Measurement` -- Energy relaxation **T1** (typically on **g<-->e**).
- `T1LongitudinalZenoMeasurementGE` -- **T1** on **g<-->e** under longitudinal drive / Zeno-like conditions.
- `T2RamseyMeasurementGE` -- **T2\*** (Ramsey) on **g<-->e**.
- `T2EchoMeasurementGE` -- **T2** (spin echo) on **g<-->e**.

- `RabiPopulationMeasurement` -- Rabi-based **population** estimation (e.g., extract \(P_g, P_e\)).

- `SingleShotMeasurementGE` -- Single-shot readout calibration/metrics for **|g>/|e>**.
- `SingleShotMeasurementGEF` -- Single-shot calibration/metrics for **|g>, |e>, |f>**.
- `SingleShotMeasurementGEFH` -- Single-shot calibration/metrics for **|g>, |e>, |f>, |h>**.

- `TimeOfFlightMeasurement` -- **Time-of-flight** / line-delay characterization.

- `TomographyMeasurement` -- Quantum state **tomography** via pre-rotations + readout.

- `TWPAConsistencyMeasurement` -- **TWPA** (travelling-wave parametric amplifier) chain consistency/health check.

- `OscilliscopeExampleMeasurement` -- Example scope-like acquisition/visualization (diagnostic).
* `PunchoutMeasurement` -- resonator spectroscopy vs gain sweep to find the **punch-out** threshold: the point where the resonator response dominates and the qubit-induced shift/contrast vanishes.


## File Descriptions
- **AmplitudeRabiMeasurementEF.py**: Calibrates standard amplitude pi-pulses for the e-f transition.
- **AmplitudeRabiMeasurementFH.py**: Calibrates amplitude pi-pulses for the f-h transition.
- **AmplitudeRabiMeasurementFtoRes.py**: Drives Rabi oscillations exchanging populations directly between the f state and the cavity.
- **AmplitudeRabiMeasurementGE.py**: Runs an amplitude Rabi to calibrate standard g-e pi-pulses.
- **BaseQubitExperiment.py**: The template script that all other experiments build from.
- **BiasQubitSpectroscopyMeasurement.py**: Sweeps external mag flux bias to map how the qubit frequency moves.
- **LengthRabiMeasurement.py**: Calibrates pi-pulses by changing their physical duration instead of power.
- **OscilliscopeExampleMeasurement.py**: Fires pulses out so you can look at them directly on a scope.
- **PunchoutMeasurement.py**: Sweeps readout power to find exactly where the cavity breaks and goes nonlinear.
- **QubitSpectroscopyMeasurementEF.py**: Locates the exact frequency of the e-f transition.
- **QubitSpectroscopyMeasurementFH.py**: Finds the frequency of the f-h transition.
- **QubitSpectroscopyMeasurementFtoRes.py**: Probes the transition moving from the f state directly into a resonator mode.
- **QubitSpectroscopyMeasurementGE.py**: Sweeps frequency to find the exact g-e transition peak.
- **RabiPopulationMeasurement.py**: Drives and measures many Rabi cycles to track stable population exchanges.
- **ResGainFreqOffsetSweepMeasurementGE.py**: Sweeps multiple axes at once to see how frequency responds to read gain changes.
- **ResStarkShift2DMeasurement.py**: Runs a 2D sweep measuring resonator Stark shifts at different drive powers.
- **ResStarkShiftSpecMeasurement.py**: Checks how much the resonator moves under steady drive adjustments.
- **ResonanceSpectroscopyMeasurementEF.py**: Finds where the cavity peak sits while the qubit is busy on the e-f transition.
- **ResonanceSpectroscopyMeasurementGE.py**: Sweeps readout frequency finding where the cavity normally sits.
- **SingleShotMeasurementGE.py**: Gets decision boundaries and fidelity for single-shot classifying of g vs e.
- **SingleShotMeasurementGEF.py**: Calibrates boundaries for single-shot separation of g, e, and f stats.
- **SingleShotMeasurementGEFH.py**: Runs sweeps to set up decision lines separating g, e, f, and h states all at once.
- **StarkShift2DMeasurement.py**: Runs a heavy 2D sweep to carefully map the AC Stark shift.
- **StarkShiftSpecMeasurement.py**: An experiment to see the qubit tuning shift purely due to cavity photons.
- **T1LongitudinalZenoMeasurementGE.py**: Looks closely at the Quantum Zeno effect by doing repeat readouts during T1 decay.
- **T1Measurement.py**: Runs a sequence to measure T1 decay.
- **T2EchoMeasurementGE.py**: Runs a Hahn Echo experiment to measure T2 coherence on the g-e transition.
- **T2RamseyMeasurementGE.py**: Runs a Ramsey experiment to get T2* for the g-e transition.
- **TWPAConsistencyMeasurement.py**: Runs an auto-check to ensure your param-amp gain stays completely steady.
- **TimeOfFlightMeasurement.py**: A sanity check sequence to dial in fixed lab cable delays.
- **TomographyMeasurement.py**: Performs complex rotation pulses so you can map out full density matrices.
- **__init__.py**: Loads all the high-level experiment wrappers. If you're adding a new experiment, import it here.
