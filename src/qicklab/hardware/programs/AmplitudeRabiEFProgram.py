"""
AmplitudeRabiEFProgram.py

This sequence runs an amplitude Rabi sweep specifically for the e-f transition. It is used to determine the right power for e-f pi-pulses.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as AmplitudeRabiEFProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class AmplitudeRabiEFProgram(AveragerProgramV2):
    """
    Run an amplitude Rabi program on the |e> --> |f> transition by sweeping the
    qubit-drive amplitude (gain) following a preparatory pi pulse on |g> --> |e>.
    The program configures the readout MUX, builds waveforms for the qubit and
    resonator, and defines a single 1-D sweep over the e-f pulse gain.

    This class is the *firmware program* that gets executed on the QICK. It
    does not itself fit or plot data; it simply plays the sequence and
    triggers readout. Acquisition/averaging and any post-processing are handled
    by the experiment wrapper that instantiates this program.

    Required configuration keys in ``cfg`` (all in QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout NCO band (Nyquist zone).
      - ``res_freq_ef`` (list[float]): Per-qubit readout LO/NCO frequencies used for the e-f manifold.
      - ``res_gain_ef`` (list[int]): Per-qubit readout gains for the e-f manifold.
      - ``res_phase`` (list[float]): Per-qubit readout phases for the MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for the readout channels.
      - ``mixer_freq`` (float): Readout mixer/IF frequency for the MUX generator.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Channel mask selecting which qubits are probed.
      - ``nqz_qubit`` (int): Qubit NCO band.
      - ``qubit_mixer_freq`` (float): Qubit mixer/IF frequency.
      - ``sigma`` (int): sigma of the Gaussian ramp used for the g-e pi pulse envelope.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pi pulse.
      - ``pi_amp`` (int): Gain (amplitude) for the g-e pi pulse.
      - ``sigma_ef`` (int): sigma of the Gaussian ramp used for the e-f envelope.
      - ``qubit_freq_ef`` (float): Drive frequency for the e-f pulse.
      - ``qubit_phase`` (float): Phase used for both qubit pulses.
      - ``start`` (int/float): Start gain for the e-f amplitude sweep.
      - ``stop`` (int/float): Stop gain for the e-f amplitude sweep.
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior determined by QickSweep1D).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``ge_ramp`` (gauss) -->  ``pi_ge`` (arb): g-e pi pulse on ``qubit_ch`` with fixed gain ``pi_amp``.
      - ``ramp`` (gauss) -->  ``qubit_pulse`` (arb): e-f pulse on ``qubit_ch`` with *swept* gain.

    Sweep / loop:
      - A single 1-D loop named ``"gainloop"`` is added with ``steps`` points.
      - ``qubit_pulse.gain`` is bound to ``QickSweep1D('gainloop', start, stop)``.

    Program flow per sweep point:
      1. Play ``pi_ge`` on ``qubit_ch`` to prepare |e>.
      2. ``delay_auto`` until completion of the pi pulse.
      3. Play the e-f pulse ``qubit_pulse`` (gain set by the current sweep point).
      4. ``delay_auto`` to the end of the e-f pulse.
      5. Play the readout ``res_pulse`` on ``res_ch``.
      6. Assert the acquisition trigger with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. The program schedules pulses and triggers acquisition; I/Q data
        are captured by the QICK readout engines and returned by the higher-level
        experiment/driver that runs this program.

    Notes:
      - All units are the native QICK units expected by ``qick.asm_v2`` (e.g.,
        clock cycles for lengths, DAC units for gains, degrees for phases, and
        the library's frequency units). See your platform config for specifics.
      - Any additional timing/alignment is handled by ``delay_auto`` calls, which
        ensure subsequent events start after the previous pulse has finished.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, waveforms, and the sweep.

        Actions:
         - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
           frequencies, gains, and phases for the e-f manifold.
         - Declare individual readout channels in ``ro_ch`` with demodulation
           phases from ``ro_phase``.
         - Register a constant readout pulse ``res_pulse`` of length ``res_length``.
         - Declare the qubit generator on ``qubit_ch`` and create:
           * ``ge_ramp`` (Gaussian) and its arb pulse ``pi_ge`` at ``qubit_freq_ge``
             with fixed gain ``pi_amp``.
           * ``ramp`` (Gaussian) and its arb pulse ``qubit_pulse`` at
             ``qubit_freq_ef`` with *swept* gain via ``QickSweep1D``.
         - Create the loop ``"gainloop"`` with ``steps`` iterations.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']
        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_ch[0],
                         mux_freqs=cfg['res_freq_ef'],
                         mux_gains=cfg['res_gain_ef'],
                         mux_phases=cfg['res_phase'],
                         mixer_freq=cfg['mixer_freq'])
        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ef'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=res_ch)

        self.add_pulse(ch=res_ch, name="res_pulse",
                       style="const",
                       length=cfg["res_length"],
                       mask=cfg["list_of_all_qubits"],
                       )

        self.declare_gen(ch=qubit_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])

        self.add_gauss(ch=qubit_ch, name="ge_ramp", sigma=cfg['sigma'], length=cfg['sigma'] * 4, even_length=False)
        self.add_pulse(ch=qubit_ch, name="pi_ge",
                       style="arb",
                       envelope="ge_ramp",
                       freq=cfg['qubit_freq_ge'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_amp'],
                       )

        self.add_gauss(ch=qubit_ch, name="ramp", sigma=cfg['sigma_ef'], length=cfg['sigma_ef'] * 4, even_length=False)
        self.add_pulse(ch=qubit_ch, name="qubit_pulse",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['qubit_freq_ef'],
                       phase=cfg['qubit_phase'],
                       gain=QickSweep1D('gainloop', cfg['start'], cfg['stop']),
                       )

        self.add_loop("gainloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the amplitude-sweep sequence and trigger readout.

        Sequence:
          1) ``pi_ge`` on ``qubit_ch`` (prepare |e>)
          2) Auto-delay until the pi pulse completes
          3) ``qubit_pulse`` on ``qubit_ch`` (e-f drive; *gain set by current sweep*)
          4) Auto-delay until e-f pulse completes
          5) ``res_pulse`` on ``res_ch`` (probe)
          6) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg["qubit_ch"], name="pi_ge", t=0)  # play ge pi pulse
        self.delay_auto(t=0.0, tag='waiting after pi')  # Wait til ge pi pulse is done before proceeding
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse", t=0) #e-f pulse
        self.delay_auto(t=0.0, tag='waiting') #wait
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0) #probe pulse
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])