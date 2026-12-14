## Todo: Discuss breaking these up into subfolders
## Naming Conventions

This directory contains all of our post-processing and plotting code for QickLab experiments. To keep it easy to navigate and maintain, please follow these rules when adding or renaming modules:

---

## 1. File names use **snake_case**

- Lowercase letters only.
- Words separated by underscores: `your_new_module.py`

## 2. Module Types & Patterns

- **Helper collections** (`*_tools.py`)  
  Group related functions that are often used together.  
  _Examples: `plot_tools.py`, `shot_tools.py`_

- **Foundational groups of functions** (`*_functions.py`)  
  Functions not tied to any particular context that are built on in other methods  
  _Example: `fit_functions.py`_

- **Data** (`*_data.py`)  
  Classes or functions for loading, parsing, and serializing data.  
  _Example: `h5_data.py`_

- **Spectroscopy analyses** (`*spec.py`)  
  Implements a specific spectroscopy workflow or algorithm.  
  _Examples: `qspec.py`, `resstarkspec.py`, `starkspec.py`_


# Adding an Analysis Class
1. Create a new file for your analysis class. The convention for the file name is that it starts with `Ana` and is followed by a name for the analysis in camel case (*e.g.*, `AnaQuickTest`).
2. Add your class definition to the file, it should inherit from `AnalysisClass`.
3. It requries a number of attributes:
  - `expt_name` (string): Subdirectory name that contains the data file(s) you want to analyze
  - `datagroup` (string): Name of the H5 group that contains the data you'll need for your analysis
  - `folder` (string): The name of the directory that contains the `H5_files` directory[Not strictly needed, always defaults to `"study_data"`]
  - `required_ana_keys` (list of strings): Key names that must be passed in `ana_params` for the analysis to work [Default: `[]`, *i.e.*, no required keys]
  - `optional_ana_keys` (list of strings): Key names that can also be passed in `ana_params` to change options for how the analysis works [Default: `[]`, *i.e.*, no optional keys]
4. The prototype class will take care of a generalized `__init__` method, so that is not needed in your class.
5. The required methods are: `load_all` and `run_analysis`, where the former loads all the data you'll need to do the analysis and saves it in a dictionary as a class attribute (`data`), and the latter performs all the analysis on the loaded data and saves the result to a dictionary as a class attribute (`result`).
6. You can add an optional `get_round` method that pulls the data for a specific run. 
7. **It is suggested to write sub-methods that do the heavy-lifting and simply call these sub-methods from the required methods enumerated above.**
8. Write a demo function for your analysis
9. Edit `__init__.py` to import your class and demo function


## File Descriptions
- **AnaAmpRabi.py**: Finds the best pi-pulse driving amplitude by fitting sin curves to amplitude Rabi data.
- **AnaAutoThreshold.py**: Automatically finds the best IQ lines to draw to separate single states.
- **AnaFastRelEx.py**: Calculates relaxation and excitation rates.
- **AnaQSpec.py**: Finds the transition frequency for the qubit by processing spectroscopy sweeps.
- **AnaRSpec.py**: Finds readout resonance frequency and linewidth kappa.
- **AnaRabiPopMeas.py**: Tracks state populations continuously during long sequences of Rabi pulses.
- **AnaRabiPopMeasQTemps.py**: Uses Rabi population tracking to estimate the effective temperature of the qubit.
- **AnaResStarkSpec.py**: Tracks how the resonator frequency moves around when you change drive power.
- **AnaResTimestream.py**: Records the resonator's response over long times to look for slowly drifting behavior.
- **AnaSSF.py**: Calculates fidelity for single-shot readouts.
- **AnaSaveRunStats.py**: Collects standard summary numbers (like T1, T2R, T2E, QSpec, RSpec, etc.) to compare different fridge cooldowns.
- **AnaStarkSpec.py**: Uses the AC Stark shift to figure out the exact photon number in the cavity.
- **AnaT1.py**: Fits an exponential decay curve to find T1.
- **AnaT2E.py**: Finds the T2 echo time by fitting an echo curve.
- **AnaT2R.py**: Finds the T2 Ramsey time and any slight detuning errors.
- **AnalysisClass.py**: The template script that all other analysis classes are built from.
- **__init__.py**: Loads the main analysis scripts. If you add a new analysis class, you need to add it to this file.
