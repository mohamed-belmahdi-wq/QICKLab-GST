# Config Folder

## File Conventions

* **Naming**: Use the pattern `*_config.py` or `config_*.py` to signal modules that load/transform configuration (e.g., `hardware_config.py`, `experiment_config.py`).
* **Docstrings**: Keep docstrings short and practical--state purpose, key args, returns, and main side effects. Prefer one-paragraph summaries over long narratives.
* **README updates**: When adding a new module, add a one-line bullet under **Folder Contents** summarizing what it does.
* **`__init__.py`**: Export new modules/functions here so they can be imported from outside this package.

## Folder Contents

This folder contains helpers for reading, validating, and shaping configuration used by experiments and hardware control.

* `config_tool.py` -- utilities for config I/O and shaping:

  * `process_experiment_config(cfg)` -- expands per-qubit sweep fields using `VNA_qubit` and offsets; validates list lengths; returns updated dict.
  * `load_system_config(qick_type, ...)` -- loads system JSONs, builds a QICK proxy (`make_proxy`), and for "box" applies RF filters/attenuators; returns a dict with `soc`, `soccfg`, and key config blocks.
  * `generic_config_generator(config_type, num_qubits, ...)` -- writes minimal template JSONs for `measurement` or `system` configs sized to `num_qubits`; returns the generated dict.


## File Descriptions
- **__init__.py**: Loads the config folder utilities. If you're adding a new tool, import it here.
- **config_tools.py**: Reads JSON config files and turns them into Python dictionaries you can use.
