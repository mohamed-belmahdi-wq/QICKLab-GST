"""
BiasQubitSpectroscopyProgram.py

This program sweeps the external magnetic flux bias while measuring the qubit frequency. It is the standard way to map out the tuning curve for flux-tunable qubits.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as BiasQubitSpectroscopyProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2

class BiasQubitSpectroscopyProgram(AveragerProgramV2):
    """
    Perform bias (or drive-frequency) qubit spectroscopy on the |g>-->|e> transition.
    The program plays a square qubit probe pulse and then reads out; a higher-level
    experiment typically sweeps an external bias (flux/voltage) or the qubit
    drive frequency across points to map out the transition.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout NCO band (Nyquist zone).
      - ``res_freq_ge`` (list[float]): Per-qubit readout frequencies for the g-e manifold.
      - ``res_gain_ge`` (list[int]): Per-qubit readout gains for the g-e manifold.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demod phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer/IF frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``nqz_qubit`` (int): Qubit NCO band.
      - ``qubit_mixer_freq`` (float): Qubit mixer/IF frequency.
      - ``qubit_length_ge`` (int): Length of the square qubit probe pulse.
      - ``bias_qubit_freq_ge`` (float): Probe drive frequency for the g-e transition
        (often stepped by the outer experiment or by reconfiguring between runs).
      - ``qubit_gain_ge`` (int): Gain (amplitude) of the qubit probe pulse.
      - ``steps`` (int): Number of measurement points (used to size the loop).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``qubit_pulse`` (const): Square probe pulse on ``qubit_ch`` at ``bias_qubit_freq_ge``
        with gain ``qubit_gain_ge`` and length ``qubit_length_ge``.

    Sweep / loop:
      - A loop named ``"freqloop"`` with ``steps`` points is defined as a measurement
        scaffold. In this implementation no on-board parameter is bound to the loop;
        the higher-level experiment is expected to update the probe frequency and/or
        external bias between points.

    Program flow per point:
      1. Play the square qubit probe ``qubit_pulse``.
      2. ``delay_auto`` until the probe ends.
      3. Play the readout ``res_pulse`` on ``res_ch``.
      4. Assert acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources and register the constant probe/readout pulses.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies, gains, and phases (g-e manifold settings).
          - Declare readout channels in ``ro_ch`` with lengths and demod phases.
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``.
          - Declare the qubit generator on ``qubit_ch`` and register a constant
            square probe ``qubit_pulse`` at ``bias_qubit_freq_ge`` with gain
            ``qubit_gain_ge`` and length ``qubit_length_ge``.
          - Create the loop ``"freqloop"`` with ``steps`` iterations (no parameter
            is bound on-board in this implementation).

        Parameters:
          - ``cfg`` (dict): Configuration dictionary described in the class docstring.

        Returns:
          - ``None`` (configures the program state).
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_ch[0],
                         mux_freqs=cfg['res_freq_ge'],
                         mux_gains=cfg['res_gain_ge'],
                         mux_phases=cfg['res_phase'],
                         mixer_freq=cfg['mixer_freq'])
        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=res_ch)

        self.add_pulse(ch=res_ch, name="res_pulse",
                       style="const",
                       length=cfg["res_length"],
                       mask=cfg["list_of_all_qubits"],
                       )

        self.declare_gen(ch=qubit_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])
        self.add_pulse(ch=qubit_ch, name="qubit_pulse", ro_ch=ro_ch[0],
                       style="const",
                       length=cfg['qubit_length_ge'],
                       freq=cfg['bias_qubit_freq_ge'],
                       phase=0,
                       gain=cfg['qubit_gain_ge'],
                       )

        self.add_loop("freqloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one probe/readout iteration and trigger acquisition.

        Sequence:
          1) ``qubit_pulse`` on ``qubit_ch`` (square probe)
          2) ``delay_auto`` until completion
          3) ``res_pulse`` on ``res_ch`` (probe/readout)
          4) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse", t=0)  # play probe pulse
        self.delay_auto(t=0.0, tag='waiting')  # Wait til qubit pulse is done before proceeding
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0)
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
