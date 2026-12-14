

## File Descriptions
- **__init__.py**: Loads all the plotting methods. If you add a new plot, you need to add it to this file.
- **box_whisker_plot.py**: Draws box and whisker charts to compare general stats quickly.
- **compare_runs_plotting.py**: Plots graphs of the current run against old saved runs.
- **cumulative_metric_plotting.py**: Plots Martinis-style cumulative distributions.
- **error_vs_metric_plotting.py**: Plots errors and standard deviations of metrics on a scatter plot.
- **histogram_plotting.py**: Plots simple histograms with Gaussians laid over them.
- **live_plotting.py**: Handles all the live real-time graph updating while you run measurements.
- **metric_vs_time_plots.py**: Tracks things like T1 or frequency drifting up and down over many hours/days.
- **metrics_vs_eachother_plotting.py**: Draws scatter plots to see if two different metrics are correlated.
- **psd_plotting.py**: Generates power spectral densities and Allan deviations to characterize noise or repeated patters from things like TLSes.
- **qspec_plotting.py**: Plots frequency sweeps directly marking the qubit transitions.
- **rabi_plotting.py**: Plots classic Rabi oscillation waves to check pi pulses.
- **res_plotting.py**: plots readout resonator spectroscopy.
- **ssf_plotting.py**: Plots IQ blobs, thresholds, and ssf.
- **stark_plotting.py**: Draws plots showing qubit frequency moving dependent on cavity photons.
- **t1_plotting.py**: Plots T1 exponential decay curves.
- **t2_plotting.py**: Plots decaying Ramsey and Echo envelopes.
- **time_of_flight_plotting.py**: Plots raw sine waves like an oscilloscope so you can align delays properly.
- **tomography_and_charge_spec_plotting.py**: Draws quantum state matrices to see your prepared state vectors.
