# Single-qubit gate set tomography using QICKLab

Single-qubit GST implementation integrated into the existing QICKLab (LabSuite) architecture. QICKLab provides the hardware configuration, pulse acquisition and single-shot readout discrimination; pyGSTi provides experimental design, reconstruction and reporting.

## GST files

| File | Role |
| --- | --- |
| `scripts/routines/RunSingleQubitGST.py` | Execute GST and save measurements and reconstruction |
| `scripts/routines/RunSingleQubitGSTRender.py` | Acquire, display and save time-resolved readout waveforms |
| `src/qicklab/hardware/programs/SingleQubitGSTProgram.py` | Define and execute the GST pulse sequence |
| `src/qicklab/experiments/SingleQubitGSTMeasurement.py` | Generate circuits, acquire shots and SSF references |
| `src/qicklab/experiments/SingleQubitGSTRender.py` | Acquire decimated readout traces for GST circuits |
| `src/qicklab/analysis/SingleQubitGSTAnalysis.py` | Classify shots, count outcomes and call pyGSTi |

All other modules in `src/qicklab/` are the original LabSuite source supplied for integration, not new GST contributions. The original documentation is retained in [README_LabSuite.md](README_LabSuite.md). Keeping the package intact preserves its existing import structure. Unrelated runners and processing scripts are omitted.

## Running in the authorized lab environment

Use the lab's working Python, QICK and QICKLab dependency environment with pyGSTi installed. Install this local copy of QICKLab from the repository root (`python -m pip install .`). Actual device configuration and access are required; see [configs/QUIET/README.md](configs/QUIET/README.md). These files must remain local. Exact compatible dependency versions should be recorded from the working laboratory environment.

Run from the existing routines directory so that relative configuration paths resolve:

```bash
cd scripts/routines
python RunSingleQubitGST.py
```

For readout waveform rendering, from that same directory:

```bash
python RunSingleQubitGSTRender.py
```

## Experimental outputs

The GST runner preserves raw and classified shot I/Q, individual outcomes, SSF references and calibration, counts, experimental configuration and design, native pyGSTi results, and the HTML report (opened automatically). The rendering runner preserves circuit-labelled time-resolved I/Q traces and time axes using LabSuite's HDF5 writer. Outputs are local and excluded from Git.

## Attribution and sharing

The original LabSuite foundation belongs to its respective authors and contributors; refer to the original documentation and packaging metadata for attribution. QICK and pyGSTi are separate dependencies and are not vendored here. This review snapshot does not confer any license or permission to redistribute upstream code. The supplied upstream snapshot has no explicit license file, and some unrelated original modules contain internal network addresses. Share only with the group's authorization and approved collaborators; do not publish publicly.

This package is intended for code review and integration, not a claim of completed hardware validation.
