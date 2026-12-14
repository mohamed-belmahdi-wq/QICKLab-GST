# Data Handling Folder

## File Conventions
- **Docstrings**: Use NumPy-style docstrings for all public functions/classes (what, params, returns).
- **README updates**: When adding a new module, add a one-line bullet under **Folder Contents** describing its theme.
- **Timestamps**: Dataset folders are named with `YYYY-MM-DD_HH-MM-SS` and parsed using `DATETIME_FMT`.
- **__init__.py**: Dont forget to add your file to the '__init__.py' file so your defintions can be used outside of this folder

## Folder Contents
This folder provides utilities to find datasets, read/write HDF5, and batch-prepare analysis-ready time series.

- `DataAggregator` -- discovers timestamped datasets across one or more sub-studies (with optional min/max date filters), then batch-runs a provided `AnalysisClass` per dataset/qubit and collects results; supports copying selected fields from `load_all()` into the final output.

- `datafile_tools.py` -- HDF5 helpers: create datasets with safe type coercion (including datetime --> epoch seconds), save per-qubit results to timestamped files, find result files for a given experiment (with optional qubit filtering), load selected fields by `data_type`, parse legacy string-encoded arrays, and extract/reshape fields.


## File Descriptions
- **DataAggregator.py**: Finds related saved data files to run batch analysis on them.
- **__init__.py**: Loads the data handling utilities. If you're adding a new tool, import it here.
- **datafile_tools.py**: Tools to read and write data to HDF5 files.
