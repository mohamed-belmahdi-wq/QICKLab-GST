"""
live_plotting.py

This handles the real-time graph updates. It ensures plots refresh while the lab instruments are running.

Dependencies:
    - visdom

Usage:
    Import the module and use the functions such as live_plotting_qspec, live_plotting_rabi, live_plotting_T1, live_plotting_T2R, live_plotting_T2E as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import visdom

def live_plotting_qspec(qubit_index, qspec, config, system_config, qick_verbose):
    I = Q = expt_mags = expt_phases = expt_pop = None
    viz = visdom.Visdom()
    if not viz.check_connection(timeout_seconds=5):
        raise RuntimeError("Visdom server not connected!")
    viz.close(win=None)  # close previous plots
    for ii in range(config["rounds"]):
        iq_list = qspec.acquire(system_config['soc'], soft_avgs=1, progress=qick_verbose)
        freqs = qspec.get_pulse_param('qubit_pulse', "freq", as_array=True)

        this_I = iq_list[qubit_index][0, :, 0]
        this_Q = iq_list[qubit_index][0, :, 1]

        if I is None:  # ii == 0
            I, Q = this_I, this_Q
        else:
            I = (I * ii + this_I) / (ii + 1.0)
            Q = (Q * ii + this_Q) / (ii + 1.0)

        viz.line(X=freqs, Y=I,
                 opts=dict(height=400, width=700, title='Qubit Spectroscopy I', showlegend=True, xlabel='expt_pts'),
                 win='QSpec_I')
        viz.line(X=freqs, Y=Q,
                 opts=dict(height=400, width=700, title='Qubit Spectroscopy Q', showlegend=True, xlabel='expt_pts'),
                 win='QSpec_Q')
    return I, Q, freqs

def live_plotting_rabi(qubit_index, amp_rabi, thresholding, config, system_config, qick_verbose):
    I = Q = expt_mags = expt_phases = expt_pop = None
    viz = visdom.Visdom()
    if not viz.check_connection(timeout_seconds=5):
        raise RuntimeError("Visdom server not connected!")

    for ii in range(config["rounds"]):
        if thresholding:
            iq_list = amp_rabi.acquire(system_config['soc'], soft_avgs=1,
                                       threshold=system_config['readout_cfg']["threshold"],
                                       angle=system_config['readout_cfg']["ro_phase"], progress=qick_verbose)
        else:
            iq_list = amp_rabi.acquire(system_config['soc'], soft_avgs=1, progress=qick_verbose)
        gains = amp_rabi.get_pulse_param('qubit_pulse', "gain", as_array=True)

        this_I = iq_list[qubit_index][0, :, 0]
        this_Q = iq_list[qubit_index][0, :, 1]

        if I is None:  # ii == 0
            I, Q = this_I, this_Q
        else:
            I = (I * ii + this_I) / (ii + 1.0)
            Q = (Q * ii + this_Q) / (ii + 1.0)

        viz.line(X=gains, Y=I, opts=dict(height=400, width=700, title='Rabi I', showlegend=True, xlabel='expt_pts'),win='Rabi_I')
        viz.line(X=gains, Y=Q, opts=dict(height=400, width=700, title='Rabi Q', showlegend=True, xlabel='expt_pts'),win='Rabi_Q')
    return I, Q, gains

def live_plotting_T1(qubit_index, t1, thresholding, config, system_config):
    I = Q = expt_mags = expt_phases = expt_pop = None
    viz = visdom.Visdom()
    if not viz.check_connection(timeout_seconds=5):
        raise RuntimeError("Visdom server not connected!")
    for ii in range(config["rounds"]):
        #iq_list = t1.acquire(self.system_config['soc'], soft_avgs=1, progress=True)
        if thresholding:
            iq_list = t1.acquire(system_config['soc'], soft_avgs=1,
                                       threshold=system_config['readout_cfg']["threshold"],
                                       angle=system_config['readout_cfg']["ro_phase"], progress=True)
        else:
            iq_list = t1.acquire(system_config['soc'], soft_avgs=1, progress=True)
        delay_times = t1.get_time_param('wait', "t", as_array=True)

        this_I = iq_list[qubit_index][0, :, 0]
        this_Q = iq_list[qubit_index][0, :, 1]

        if I is None:  # ii == 0
            I, Q = this_I, this_Q
        else:
            I = (I * ii + this_I) / (ii + 1.0)
            Q = (Q * ii + this_Q) / (ii + 1.0)

        viz.line(X=delay_times, Y=I, opts=dict(height=400, width=700, title='T1 I', showlegend=True, xlabel='expt_pts'),win='T1_I')
        viz.line(X=delay_times, Y=Q, opts=dict(height=400, width=700, title='T1 Q', showlegend=True, xlabel='expt_pts'),win='T1_Q')
    return I, Q, delay_times

def live_plotting_T2R(qubit_index, ramsey, thresholding, config, system_config):
    I = Q = expt_mags = expt_phases = expt_pop = None
    viz = visdom.Visdom()
    if not viz.check_connection(timeout_seconds=5):
        raise RuntimeError("Visdom server not connected!")

    for ii in range(config["rounds"]):
        if thresholding:
            iq_list = ramsey.acquire(system_config['soc'], soft_avgs=1,
                                     threshold=system_config['readout_cfg']["threshold"],
                                     angle=system_config['readout_cfg']["ro_phase"])
        else:
            iq_list = ramsey.acquire(system_config['soc'], soft_avgs=1)

        delay_times = ramsey.get_time_param('wait', "t", as_array=True)

        this_I = iq_list[qubit_index][0, :, 0]
        this_Q = iq_list[qubit_index][0, :, 1]

        if I is None:  # ii == 0
            I, Q = this_I, this_Q
        else:
            I = (I * ii + this_I) / (ii + 1.0)
            Q = (Q * ii + this_Q) / (ii + 1.0)

        viz.line(X=delay_times, Y=I, opts=dict(height=400, width=700, title='T2 Ramsey I', showlegend=True, xlabel='expt_pts'),win='T2R_I')
        viz.line(X=delay_times, Y=Q, opts=dict(height=400, width=700, title='T2 Ramsey Q', showlegend=True, xlabel='expt_pts'),win='T2R_Q')
    return I, Q, delay_times

def live_plotting_T2E(self, echo,thresholding):
    I = Q = expt_mags = expt_phases = expt_pop = None
    viz = visdom.Visdom()
    if not viz.check_connection(timeout_seconds=5):
        raise RuntimeError("Visdom server not connected!")
    for ii in range(self.config["rounds"]):
        if thresholding:
            iq_list = echo.acquire(self.system_config['soc'], soft_avgs=1,
                                   threshold=self.system_config['readout_cfg']["threshold"],
                                   angle=self.system_config['readout_cfg']["ro_phase"], progress=self.qick_verbose)
        else:
            iq_list = echo.acquire(self.system_config['soc'], soft_avgs=1, progress=self.qick_verbose)

        delay_times1 = echo.get_time_param('wait1', "t", as_array=True)
        delay_times2 = echo.get_time_param('wait2', "t", as_array=True)
        delay_times = delay_times1 + delay_times2

        this_I = iq_list[self.QubitIndex][0, :, 0]
        this_Q = iq_list[self.QubitIndex][0, :, 1]

        if I is None:  # ii == 0
            I, Q = this_I, this_Q
        else:
            I = (I * ii + this_I) / (ii + 1.0)
            Q = (Q * ii + this_Q) / (ii + 1.0)

        viz.line(X=delay_times, Y=I, opts=dict(height=400, width=700, title='T2 Echo I', showlegend=True, xlabel='expt_pts'),win='T2E_I')
        viz.line(X=delay_times, Y=Q, opts=dict(height=400, width=700, title='T2 Echo Q', showlegend=True, xlabel='expt_pts'),win='T2E_Q')
    return I, Q, delay_times