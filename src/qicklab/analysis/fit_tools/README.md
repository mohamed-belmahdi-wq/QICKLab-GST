

## File Descriptions
- **__init__.py**: Loads the curve fitting scripts. If you add a new fit function, you need to add it to this file.
- **fit_functions.py**: Stores basic math equations like Gaussians, Lorentzians, and Sine waves to use in fitters.
- **fit_tools.py**: Wraps scipy tools to fit noisy lab data to various curves.
- **qtemps_tools.py**: Fitting equations focused just on figuring out effective qubit temperatures.
- **ssf_tools.py**: Methods used to draw cutoff lines for single-shot readout fidelity.
- **stark_tools.py**: Converts applied drive power to cavity photon numbers.
