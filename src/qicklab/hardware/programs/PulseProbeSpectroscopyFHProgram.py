"""
PulseProbeSpectroscopyFHProgram.py

This runs pulsed spectroscopy to locate the frequency of the f-h transition. It is used when investigating higher qubit levels.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as PulseProbeSpectroscopyFHProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class PulseProbeSpectroscopyFHProgram(AveragerProgramV2):
    """
    Run an f-h pulse-probe spectroscopy experiment by preparing ``|f>`` with
    sequential ``ge_pi_pulse`` then ``ef_pi_pulse``, followed by a **constant-length**
    f-h probe pulse (``qubit_pulse``) whose **frequency is swept**. The program
    configures the readout MUX (e-f manifold), builds the qubit/resonator pulses,
    and defines a single 1-D sweep over the f-h probe frequency.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ef`` (list[float]): Per-qubit readout frequencies for the e-f manifold (MUX config and demod).
      - ``res_gain_ef`` (list[int]): Per-qubit readout gains for the MUX generator (e-f settings).
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``nqz_qubit`` (int): Qubit Nyquist zone.
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency.
      - ``sigma`` (int): Width for the Gaussian envelope used by the g-e pi pulse.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pi pulse.
      - ``qubit_phase`` (float): Phase used for qubit pulses.
      - ``pi_amp`` (int/float): Gain for the g-e pi pulse.
      - ``sigma_ef`` (int): Width for the Gaussian envelope used by the e-f pi pulse.
      - ``qubit_freq_ef`` (float): Drive frequency for the e-f pi pulse.
      - ``pi_ef_amp`` (int/float): Gain for the e-f pi pulse.
      - ``qubit_length_ge`` (int): Constant length used for the f-h probe pulse.
      - ``qubit_gain_fh`` (int/float): Gain for the f-h probe pulse.
      - ``start`` (int/float): Start frequency for the f-h probe sweep.
      - ``stop`` (int/float): Stop frequency for the f-h probe sweep.
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior per ``QickSweep1D``).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``geramp`` (gauss) --> ``ge_pi_pulse`` (arb): g-e pi pulse on ``qubit_ch`` at ``qubit_freq_ge`` with fixed ``pi_amp``.
      - ``eframp`` (gauss) --> ``ef_pi_pulse`` (arb): e-f pi pulse on ``qubit_ch`` at ``qubit_freq_ef`` with fixed ``pi_ef_amp``.
      - ``qubit_pulse`` (const): f-h probe on ``qubit_ch`` with swept ``freq``, fixed ``length=qubit_length_ge``, ``phase=0``, and ``gain=qubit_gain_fh``.

    Sweep / loop:
      - One 1-D loop named ``"freqloop"`` with ``steps`` points.
      - ``qubit_pulse freq`` is bound to ``QickSweep1D('freqloop', start, stop)`` (inclusive behavior per ``QickSweep1D``).

    Program flow per sweep point:
      1. Play ``ge_pi_pulse`` on ``qubit_ch`` (prepare ``|e>``).
      2. ``delay_auto`` with 0.0 (no tag).
      3. Play ``ef_pi_pulse`` on ``qubit_ch`` (promote to ``|f>``).
      4. ``delay_auto`` with 0.0 (no tag).
      5. Play ``qubit_pulse`` on ``qubit_ch`` (f-h probe; frequency set by current sweep).
      6. ``delay_auto`` with ``t=0.0`` (tag ``'waiting'``).
      7. Play the readout ``res_pulse`` on ``res_ch``.
      8. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, pulses, and the f-h probe-frequency sweep.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ef``, ``res_gain_ef``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ef`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``, masked by ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``geramp`` (Gaussian) --> ``ge_pi_pulse`` at ``qubit_freq_ge`` with phase ``qubit_phase`` and gain ``pi_amp``.
            * ``eframp`` (Gaussian) --> ``ef_pi_pulse`` at ``qubit_freq_ef`` with phase ``qubit_phase`` and gain ``pi_ef_amp``.
            * ``qubit_pulse`` (const) with length ``qubit_length_ge``, phase 0, gain ``qubit_gain_fh``,
              and *swept* ``freq`` via ``QickSweep1D('freqloop', start, stop)``.
          - Create the loop ``"freqloop"`` with ``steps`` iterations.
        """
        ro_chs = cfg['ro_ch']
        gen_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        self.declare_gen(ch=gen_ch, nqz=cfg['nqz_res'], ro_ch=ro_chs[0],
                         mux_freqs=cfg['res_freq_ef'],
                         mux_gains=cfg['res_gain_ef'],
                         mux_phases=cfg['res_phase'],
                         mixer_freq=cfg['mixer_freq'])

        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ef'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=gen_ch)

        self.add_pulse(ch=gen_ch, name="res_pulse",
                       style="const",
                       length=cfg["res_length"],
                       mask=cfg["list_of_all_qubits"]  # [0, 1, 2, 3, 4, 5],
                       )

        self.declare_gen(ch=qubit_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])

        self.add_gauss(ch=qubit_ch, name="geramp", sigma=cfg['sigma'], length=cfg['sigma'] * 4, even_length=False)

        self.add_pulse(ch=qubit_ch, name="ge_pi_pulse",
                       style="arb",
                       envelope="geramp",
                       freq=cfg['qubit_freq_ge'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_amp'],
                       )
        self.add_gauss(ch=qubit_ch, name="eframp", sigma=cfg['sigma_ef'], length=cfg['sigma_ef'] * 4, even_length=False)

        self.add_pulse(ch=qubit_ch, name="ef_pi_pulse",
                       style="arb",
                       envelope="eframp",
                       freq=cfg['qubit_freq_ef'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_ef_amp'],
                       )

        # print('FH',cfg['qubit_length_ge'], cfg['qubit_freq_fh'],cfg['qubit_gain_fh'])
        self.add_pulse(ch=qubit_ch, name="qubit_pulse", ro_ch=ro_chs[0],
                       style="const",
                       length=cfg['qubit_length_ge'],
                       freq= QickSweep1D('freqloop', cfg['start'], cfg['stop']),
                       phase=0,
                       gain=cfg['qubit_gain_fh'],
                       )

        self.add_loop("freqloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the f-h probe-frequency sweep and trigger readout.

        Sequence:
          1) ``ge_pi_pulse`` on ``qubit_ch`` (prepare ``|e>``)
          2) ``delay_auto`` with 0.0 (no tag)
          3) ``ef_pi_pulse`` on ``qubit_ch`` (promote to ``|f>``)
          4) ``delay_auto`` with 0.0 (no tag)
          5) ``qubit_pulse`` on ``qubit_ch`` (f-h probe; swept frequency)
          6) ``delay_auto`` with t=0.0 (tag ``'waiting'``)
          7) ``res_pulse`` on ``res_ch`` (probe)
          8) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg["qubit_ch"], name="ge_pi_pulse", t=0)  # play pulse
        self.delay_auto(0.0)
        self.pulse(ch=self.cfg["qubit_ch"], name="ef_pi_pulse", t=0)  # play pulse
        self.delay_auto(0.0)
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse", t=0)  # play f-h pulse
        self.delay_auto(t=0.0, tag='waiting')  # Wait til qubit e-f pulse is done before proceeding
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0) #readout
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
