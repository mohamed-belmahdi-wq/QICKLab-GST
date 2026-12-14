"""
AmplitudeRabiProgramFtoRes.py

This runs a Rabi sequence that specifically targets the transition between the f state and the readout cavity mode itself. It is used for looking at cavity coupling.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as AmplitudeRabiProgramFtoRes as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class AmplitudeRabiProgramFtoRes(AveragerProgramV2):
    """
    Run an f-->resonator probe experiment by preparing ``|f>`` (via sequential
    ``pi_ge`` then ``pi_ef``) and sweeping the **frequency** of a probe pulse
    (``pi_f2res``). The program configures the readout MUX, builds the qubit/
    resonator waveforms, and defines a single 1-D sweep over the probe
    frequency.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ge`` (list[float]): Per-qubit readout MUX frequencies for configuring the readout generator.
      - ``res_gain_ge`` (list[int]): Per-qubit readout MUX gains for the readout generator.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``res_freq_ef`` (list[float]): Per-qubit readout demod frequencies used in ``declare_readout``.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``nqz_qubit`` (int): Qubit Nyquist zone.
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency.
      - ``sigma`` (int): Width for g-e Gaussian envelopes.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pulse.
      - ``qubit_phase`` (float): Phase used for all qubit pulses.
      - ``pi_amp`` (int/float): Gain for the ``pi_ge`` pulse.
      - ``sigma_ef`` (int): Width for e-f Gaussian envelopes.
      - ``qubit_freq_ef`` (float): Drive frequency for the e-f pulse.
      - ``pi_ef_amp`` (int/float): Gain for the ``pi_ef`` pulse.
      - ``pi_f2res_amp`` (int/float): Gain for the ``pi_f2res`` probe pulse.
      - ``start`` (int/float): Start frequency for the probe sweep.
      - ``stop`` (int/float): Stop frequency for the probe sweep.
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior per ``QickSweep1D``).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``ge_ramp`` (gauss) --> ``pi_ge`` (arb): g-e pi pulse on ``qubit_ch`` at ``qubit_freq_ge`` with fixed ``pi_amp``.
      - ``eframp`` (gauss) --> ``pi_ef`` (arb): e-f pi pulse on ``qubit_ch`` at ``qubit_freq_ef`` with fixed ``pi_ef_amp``.
      - ``ramp`` (gauss) --> ``pi_f2res`` (arb): probe on ``qubit_ch`` with swept ``freq``.

    Sweep / loop:
      - One 1-D loop named ``"gainloop"`` with ``steps`` points.
      - ``pi_f2res freq`` is bound to ``QickSweep1D('freqloop', start, stop)`` (inclusive behavior per ``QickSweep1D``).

    Program flow per sweep point:
      1. Play ``pi_ge`` on ``qubit_ch`` (prepare ``|e>``).
      2. ``delay_auto`` until completion (tag ``'waiting after pi_ge'``).
      3. Play ``pi_ef`` on ``qubit_ch`` (promote to ``|f>``).
      4. ``delay_auto`` until completion (tag ``'waiting after pi_ef'``).
      5. Play the probe ``pi_f2res`` on ``qubit_ch`` (frequency set by current sweep).
      6. ``delay_auto`` until completion (tag ``'waiting'``).
      7. Play the readout ``res_pulse`` on ``res_ch``.
      8. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, waveforms, and the probe-frequency sweep.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ge``, ``res_gain_ge``, ``res_phase``)
            and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` at demod freqs ``res_freq_ef`` with
            lengths ``res_length`` and demod phases ``ro_phase`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``
            masked by ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ge_ramp`` (Gaussian) --> ``pi_ge`` at ``qubit_freq_ge`` with phase
              ``qubit_phase`` and fixed gain ``pi_amp``.
            * ``eframp`` (Gaussian) --> ``pi_ef`` at ``qubit_freq_ef`` with phase
              ``qubit_phase`` and fixed gain ``pi_ef_amp``.
            * ``ramp`` (Gaussian) --> ``pi_f2res`` with phase ``qubit_phase``, fixed
              gain ``pi_f2res_amp``, and swept ``freq`` via
              ``QickSweep1D('freqloop', start, stop)``.
          - Create the loop ``"gainloop"`` with ``steps`` iterations.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']
        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_ch[0],
                         mux_freqs=cfg['res_freq_ge'],
                         mux_gains=cfg['res_gain_ge'],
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
        self.add_gauss(ch=qubit_ch, name="eframp", sigma=cfg['sigma_ef'], length=cfg['sigma_ef'] * 4, even_length=False)
        self.add_pulse(ch=qubit_ch, name="pi_ef",
                       style="arb",
                       envelope="eframp",
                       freq=cfg['qubit_freq_ef'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_ef_amp'],
                       )

        # self.declare_gen(ch=qubit_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])
        # self.add_pulse(ch=res_ch, name="res_pulse",
        #                style="const",
        #                length=cfg["res_length"],
        #                mask=cfg["list_of_all_qubits"],
        #                )

        self.add_gauss(ch=qubit_ch, name="ramp", sigma=cfg['sigma'], length=cfg['sigma'] * 4, even_length=False)
        self.add_pulse(ch=qubit_ch, name="pi_f2res",
                       style="arb",
                       envelope="ramp",
                       freq=QickSweep1D('freqloop', cfg['start'], cfg['stop']),
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_f2res_amp'],
                       )

        self.add_loop("gainloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the probe-frequency sweep sequence and trigger
        readout.

        Sequence:
          1) ``pi_ge`` on ``qubit_ch`` (prepare ``|e>``)
          2) ``delay_auto`` until completion (tag ``'waiting after pi_ge'``)
          3) ``pi_ef`` on ``qubit_ch`` (prepare ``|f>``)
          4) ``delay_auto`` until completion (tag ``'waiting after pi_ef'``)
          5) ``pi_f2res`` on ``qubit_ch`` (frequency set by current sweep)
          6) ``delay_auto`` until completion (tag ``'waiting'``)
          7) ``res_pulse`` on ``res_ch`` (probe)
          8) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg["qubit_ch"], name="pi_ge", t=0)  # play ge pi pulse
        self.delay_auto(t=0.0, tag='waiting after pi_ge')  # Wait til qubit pulse is done before proceeding
        self.pulse(ch=self.cfg["qubit_ch"], name="pi_ef", t=0)  # play ge pi pulse
        self.delay_auto(t=0.0, tag='waiting after pi_ef')  # Wait til qubit pulse is done before proceeding

        self.pulse(ch=self.cfg["qubit_ch"], name="pi_f2res", t=0)  # play probe pulse
        self.delay_auto(t=0.0, tag='waiting')  # Wait til qubit pulse is done before proceeding
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0)
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
