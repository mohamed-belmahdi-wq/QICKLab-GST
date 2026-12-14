# Utils Folder

## File Conventions
- **Naming**: Use the pattern `theme_utils.py`, where `theme` reflects a shared purpose or common library (e.g., `time_utils.py`, `log_utils.py`).
- **Docstrings**: Add NumPy-style docstrings to every new function describing what it does, parameters, returns, and examples if useful.
- **README updates**: When adding a new module, add a one-line bullet under **Folder Contents** describing its theme.
- **__init__.py**: Dont forget to add your file to the '__init__.py' file so your defintions can be used outside of this folder

## Folder Contents
This folder contains standalone helpers that can be imported in classes or scripts:

* `visdom_utils.py` -- **Visdom** plotting utilities (setup/connection checks and helpers) for live visualization.
* `ana_utils.py` -- rotate/threshold I-Q, 1D moving-average (win=5), split into continuous segments, sort datetime+values, get longest segment, find x maximizing avg |y-offset|.
* `cfg_file_utils.py` -- save/load configs to HDF5 (`<outer>/Data_h5/configs`), convert nested data to HDF5-safe types, build qubit gain mask.
* `data_utils.py` -- low-level parsing & type handling: detect numeric strings, normalize bytes/arrays to strings (`"None"`-->`None`), parse list/nested-list strings to floats, unwrap singleton lists, build per-qubit data dicts, remove `None`s while keeping paired lists aligned.
* `file_utils.py` -- create timestamped experiment folder trees (optimization/study_data/documentation + notes file), list `.h5` files in dirs, print HDF5 file attributes/dataset previews.
* `log_utils.py` -- configure an isolated, non-propagating logger that writes timestamped messages to a specified file (avoids upstream package logs).
* `time_utils.py` -- convert between `datetime` and Unix timestamps, safely handle bad/NaN timestamps, compute minutes since a start time, convert sorted datetimes to relative seconds.


## File Descriptions
- **__init__.py**: Loads basic lab utility functions. If you're adding a new tool, import it here.
- **ana_utils.py**: General data manipulation tools like thresholding, rolling arrays, and splitting data.
- **cfg_file_utils.py**: Saves your Python dictionaries as attributes into HDF5 files.
- **data_utils.py**: Helps manage nasty nested data structures and handles string to number conversions.
- **file_utils.py**: Creates standard lab folders and helps search for specific data files.
- **log_utils.py**: Sets up logging so you can save print statements to debug files.
- **time_utils.py**: Converts timestamps and dates back and forth easily.
- **visdom_utils.py**: Connects to a Visdom server to plot data live while experiments run.
