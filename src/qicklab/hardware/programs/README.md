# Programs Folder

## File Conventions
- **Docstrings**: Add NumPy-style docstrings to every new class/function (what it does, parameters, returns).
- **README updates**: When adding a new program, add a one-line bullet below describing the experiment.
- **Class names**: Each file should be named after its class; the name should reflect the qubit experiment.
- **__init__.py**: Don't forget to add your file to the `__init__.py` file so your definitions can be used outside of this folder.

## Common Class Structure
All classes here are **firmware programs** that run on the QICK and inherit from `AveragerProgramV2`. They schedule pulses, define sweeps/loops, and trigger readout. A higher-level *Experiment* class wraps these programs to acquire, fit, and plot results.

Each program class typically contains:

1. **Class Docstring**
   - Name the transition(s) and the goal (e.g., amplitude Rabi, spectroscopy, T1/T2...).
   - List **required `cfg` keys**: channel assignments, frequencies, gains, phases, lengths, sweep parameters, trigger timing, etc.
   - Summarize **pulses/envelopes** created and **sweeps/loops** (e.g., `QickSweep1D` bound to gain or frequency).
   - Outline the **program flow** per sweep point and clarify that data are captured by the readout engines (return value is `None`).

2. **`_initialize(self, cfg)`**
   - Declare generators and readout channels (e.g., `declare_gen`, `declare_readout`).
   - Build envelopes and pulses (e.g., `add_gauss`, `add_pulse`) for qubit and resonator.
   - Register constant readout pulses and any MUX settings (freqs, gains, phases).
   - Define **sweeps** (e.g., `QickSweep1D('loopname', start, stop)`) and create **loops** (`add_loop('loopname', steps)`).
   - Bind swept parameters (e.g., pulse `.gain` or `.freq`) to the declared sweep.

3. **`_body(self, cfg)`**
   - Execute **one loop iteration** of the sequence:
     - Play preparation pulses (e.g., g-->e, e-->f), then the **target drive** (e.g., swept gain/frequency).
     - Insert `delay_auto(...)` as needed between pulses.
     - Play the **readout pulse** on the resonator channel.
     - Issue **`trigger`** with `ros=...` and `t=...` to start acquisition at the desired offset.

4. **Data Handling**
   - Programs themselves **do not return** I/Q; the experiment wrapper invokes `.acquire(...)` on the program and collects/averages data, optionally with thresholding or live plotting.

### Example: Amplitude Rabi (f<-->h) Pattern
- **Goal**: Sweep **qubit-drive amplitude** for the f-h transition after preparing \|f> via sequential g-->e and e-->f pi pulses.
- **Required `cfg` keys** (typical): `ro_ch`, `res_ch`, `qubit_ch`, `res_freq_*`, `res_gain_*`, `res_phase`, `ro_phase`, `mixer_freq`, `res_length`, `list_of_all_qubits`, `nqz_*`, `qubit_mixer_freq`, `sigma*`, `qubit_freq_*`, `pi_*_amp`, `qubit_phase`, `start`, `stop`, `steps`, `trig_time`.
- **Sweeps**: `QickSweep1D('gainloop', start, stop)` bound to the **f-h** pulse **gain**; `add_loop('gainloop', steps)`.
- **Flow**: pi(g-->e) --> delay --> pi(e-->f) --> delay --> **swept f-h** pulse --> delay --> **readout pulse** --> **trigger**.

## Folder Contents
Classes here inherit from `AveragerProgramV2` and implement superconducting-qubit experiments:

- `AmplitudeRabiGEProgram` -- Rabi amplitude sweep on the **g<-->e** transition.
- `AmplitudeRabiEFProgram` -- Rabi amplitude sweep on the **e<-->f** transition.
- `AmplitudeRabiFHProgram` -- Rabi amplitude sweep on the **f<-->h** transition.
- `AmplitudeRabiProgramFtoRes` -- Drive from **f** and probe/read via the **resonator**; amplitude scan.

- `LengthRabiGEProgram` -- Rabi **pulse-length** sweep on the **g<-->e** transition.

- `PulseProbeSpectroscopyGEProgram` -- Pulse-probe spectroscopy of **g<-->e** (sweep frequency/amp, probe via readout).
- `PulseProbeSpectroscopyEFProgram` -- Pulse-probe spectroscopy of **e<-->f**.
- `PulseProbeSpectroscopyFHProgram` -- Pulse-probe spectroscopy of **f<-->h**.
- `PulseProbeSpectroscopyProgramFtoRes` -- Drive **f** level; probe via **resonator** response.

- `SingleToneSpectroscopyGEProgram` -- Single-tone spectroscopy of **g<-->e** (sweep drive frequency).
- `SingleToneSpectroscopyEFProgram` -- Single-tone spectroscopy of **e<-->f**.

- `StarkShiftSpectroscopyProgram` -- Measure qubit Stark shift vs control tone (1D sweep).
- `StarkShift2DProgram` -- 2D Stark shift mapping vs two controls (e.g., power x frequency).
- `ResStarkShiftSpectroscopyProgram` -- Resonator Stark shift spectroscopy (shift vs drive).
- `ResStarkShift2DProgram` -- 2D resonator Stark shift mapping.

- `T1GEProgram` -- Energy relaxation **T1** on **g<-->e** (variable delay after excitation).
- `T1GEWithContinuousPulse` -- T1 on **g<-->e** with an added continuous (CW) tone.
- `T1EFProgram` -- **T1** on **e<-->f**.
- `T1EFWithContinuousPulse` -- **T1** on **e<-->f** with CW tone.
- `T1FGProgram` -- **T1** on **f<-->g** (non-adjacent decay path characterization).
- `T1FHProgram` -- **T1** on **f<-->h**.
- `T1FHWithContinuousPulse` -- **T1** on **f<-->h** with CW tone.
- `T1LongitudinalZenoGEProgram` -- **T1** on **g<-->e** under longitudinal drive / Zeno-like continuous measurement conditions.

- `T2RamseyGEProgram` -- **T2\*** (Ramsey) on **g<-->e** (detuned pi/2-wait-pi/2).
- `T2RamseyGEProgramWithContinuousPulse` -- Ramsey with an added CW tone.
- `T2EchoGEProgram` -- **T2** (spin echo) on **g<-->e** (pi/2-tau-pi-tau-pi/2).
- `T2EchoGEWithContinuousPulse` -- Echo with a CW tone.
- `DynamicalDecouplingGEProgram` -- Dynamical decoupling on **g<-->e** (multi-pi sequences like CPMG/XY).
- `DynamicalDecouplingGEWithContinuousPulseProgram` -- Decoupling on **g<-->e** with CW tone.

- `RabiPopulationMeasurementsPgProgram` -- Rabi-based population measurement emphasizing **P_g** extraction.
- `RabiPopulationMeasurementsPeProgram` -- Rabi-based population measurement emphasizing **P_e** extraction.

- `SingleShotProgramG` -- Single-shot readout calibration/prep for **|g>**.
- `SingleShotProgramE` -- Single-shot readout calibration/prep for **|e>**.
- `SingleShotProgramF` -- Single-shot readout calibration/prep for **|f>**.
- `SingleShotProgramH` -- Single-shot readout calibration/prep for **|h>**.

- `TimeOfFlightProgram` -- Measure line/cable delays (pulse-->response time-of-flight).
- `TomographyProgram` -- Quantum state tomography via pre-rotations and single-shot/readout.
- `OscilliscopeExampleProgram` -- Example utility to capture/display scope-like traces from the setup.


## File Descriptions
- **AmplitudeRabiEFProgram.py**: Runs an amplitude Rabi sequence on the e-f transition.
- **AmplitudeRabiFHProgram.py**: Runs an amplitude Rabi sequence on the f-h transition.
- **AmplitudeRabiGEProgram.py**: Runs a standard amplitude Rabi sweep to tune up g-e pi-pulses.
- **AmplitudeRabiProgramFtoRes.py**: Runs a Rabi sequence on the transition between the f state and the readout cavity.
- **BiasQubitSpectroscopyProgram.py**: Sweeps flux bias and measures the qubit frequency to map the tuning curve.
- **DynamicalDecouplingGEProgram.py**: Runs sequences of pi-pulses to extend qubit coherence (dynamical decoupling).
- **DynamicalDecouplingGEWithContinuousPulseProgram.py**: Runs a dynamical decoupling sequence on g-e with a constant background pulse.
- **LengthRabiGEProgram.py**: Runs a Rabi sequence by changing pulse length instead of pulse amplitude.
- **OscilliscopeExampleProgram.py**: Sends out simple pulses to look at on an oscilloscope for debugging.
- **PulseProbeSpectroscopyEFProgram.py**: Runs pulsed spectroscopy to find the e-f transition frequency.
- **PulseProbeSpectroscopyFHProgram.py**: Runs pulsed spectroscopy to find the f-h transition frequency.
- **PulseProbeSpectroscopyGEProgram.py**: Runs pulsed spectroscopy to find the g-e qubit frequency.
- **PulseProbeSpectroscopyProgramFtoRes.py**: Runs pulsed spectroscopy to look at the f state to cavity transition.
- **RabiPopulationMeasurementsPeProgram.py**: Tracks the excited state population over time under a Rabi drive.
- **RabiPopulationMeasurementsPgProgram.py**: Tracks the ground state population over time using Rabi pulses.
- **ResStarkShift2DProgram.py**: Maps out how the resonator frequency shifts under different drive powers.
- **ResStarkShiftSpectroscopyProgram.py**: Looks at how the readout frequency shifts when adding more cavity photons.
- **SingleShotProgramE.py**: Calibrates single-shot readout to detect the e state.
- **SingleShotProgramF.py**: Calibrates single-shot readout to detect the f state.
- **SingleShotProgramG.py**: Calibrates single-shot readout to detect the g state.
- **SingleShotProgramH.py**: Calibrates single-shot readout to detect the h state.
- **SingleToneSpectroscopyEFProgram.py**: Runs standard continuous wave spectroscopy to find the e-f transition.
- **SingleToneSpectroscopyGEProgram.py**: Runs a continuous wave sweep to map the g-e qubit transition.
- **StarkShift2DProgram.py**: Measures how the qubit frequency shifts under different readout powers.
- **StarkShiftSpectroscopyProgram.py**: Measures how the qubit frequency shifts based on readout power.
- **T1EFProgram.py**: Measures T1 for the e-f transition.
- **T1EFWithContinuousPulse.py**: Measures T1 for the e-f transition with a background pulse applied.
- **T1FGProgram.py**: Measures T1 for the f-g transition.
- **T1FHProgram.py**: Measures T1 for the f-h transition.
- **T1FHWithContinuousPulse.py**: Measures T1 for the f-h transition with a constant background pulse.
- **T1GEProgram.py**: Measures the standard T1 relaxation time for the g-e transition.
- **T1GEWithContinuousPulse.py**: Measures T1 on g-e with a steady background pulse.
- **T1LongitudinalZenoGEProgram.py**: Checks steady state populations with repeated weak measurements during T1 decay.
- **T2EchoGEProgram.py**: Measures the T2 echo time for the g-e transition.
- **T2EchoGEWithContinuousPulse.py**: Runs a standard Hahn echo sequence on g-e with a constant drive applied.
- **T2RamseyGEProgram.py**: Measures the T2 Ramsey time for the standard g-e transition.
- **T2RamseyGEProgramWithContinuousPulse.py**: Measures T2 Ramsey on g-e while keeping a constant background pulse running.
- **TimeOfFlightProgram.py**: Measures the round-trip signal delay through the fridge cables.
- **TomographyProgram.py**: Runs sequences to map out full quantum states (state tomography).
- **__init__.py**: Loads all the program sequences in this folder. If you're adding a new program, import it here.
