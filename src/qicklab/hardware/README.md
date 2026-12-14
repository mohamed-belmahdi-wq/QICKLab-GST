# Hardware Folder

## File Conventions
- **Docstrings**: Add NumPy-style docstrings to every new function describing what it does, parameters, returns, and examples if useful.
- **README updates**: When adding a new module, add a one-line bullet under **Folder Contents** describing its theme.
- **__init__.py**: Don't forget to add your file to the `__init__.py` file so your definitions can be used outside of this folder.

## Folder Contents
This folder contains standalone helpers that can be imported in classes or scripts, as well as a folder called `Programs` for classes that inherit from `AveragerProgramV2` and are designed to be sent to QICK. The following files are contained in this folder:

* `build_state.py` -- assemble per-qubit state dictionaries from a composite `system_config`; includes helpers to pull channel mappings, readout settings, and qubit parameters, plus builders for single-qubit and all-qubit states.
* `qick_tools.py` -- create a Pyro4 proxy to a QICK server and wrap its remote configuration in `QickConfig`; configures serializer/pickle protocol and connects via name server (`ns_host`, `ns_port`, `proxy_name`).


## File Descriptions
- **__init__.py**: Sets up the hardware folder. If you're adding a new tool, import it here.
- **build_state.py**: Builds dictionaries to keep track of qubit and readout settings.
- **qick_tools.py**: Tools to connect to and configure the QICK boards.
