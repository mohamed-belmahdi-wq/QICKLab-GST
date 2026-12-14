"""
AmplitudeRabiFHProgram.py

This runs an amplitude Rabi sequence specifically targeted at the f-h transition. You use this to calibrate pi-pulses for those energy levels.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as AmplitudeRabiFHProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D


class AmplitudeRabiFHProgram(AveragerProgramV2):
    """
    Run an amplitude Rabi program on the |f>--> |h> transition by sweeping the
    qubit-drive amplitude (gain) after preparing |f> with sequential pi pulses
    on |g>--> |e> and |e>--> |f>. The program configures the readout MUX, builds
    qubit/resonator waveforms, and defines a single 1-D sweep over the f-h
    pulse gain.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout NCO band (Nyquist zone).
      - ``res_freq_ef`` (list[float]): Per-qubit readout frequencies used for e-f manifold.
      - ``res_gain_ef`` (list[int]): Per-qubit readout gains for e-f manifold.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demod phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer/IF frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``nqz_qubit`` (int): Qubit NCO band.
      - ``qubit_mixer_freq`` (float): Qubit mixer/IF frequency.
      - ``sigma`` (int): sigma for the g-e pi pulse envelope.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pi pulse.
      - ``pi_amp`` (int): Gain for the g-e pi pulse.
      - ``sigma_ef`` (int): sigma for the e-f pi pulse envelope.
      - ``qubit_freq_ef`` (float): Drive frequency for the e-f pi pulse.
      - ``pi_ef_amp`` (int): Gain for the e-f pi pulse.
      - ``sigma_fh`` (int): sigma for the f-h swept pulse envelope.
      - ``qubit_freq_fh`` (float): Drive frequency for the f-h pulse.
      - ``qubit_phase`` (float): Phase used for all qubit pulses (unless otherwise noted).
      - ``start`` (int/float): Start gain for the f-h amplitude sweep.
      - ``stop`` (int/float): Stop gain for the f-h amplitude sweep.
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior per ``QickSweep1D``).
      - ``trig_time`` (int): Time from start of readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``geramp`` (gauss) -->  ``ge_pi_pulse`` (arb): g-e pi on ``qubit_ch`` with fixed gain ``pi_amp``.
      - ``eframp`` (gauss) -->  ``ef_pi_pulse`` (arb): e-f pi on ``qubit_ch`` with fixed gain ``pi_ef_amp``.
      - ``ramp`` (gauss) -->  ``qubit_pulse`` (arb): f-h pulse on ``qubit_ch`` with *swept* gain.

    Sweep / loop:
      - One 1-D loop named ``"gainloop"`` with ``steps`` points.
      - ``qubit_pulse.gain`` is bound to ``QickSweep1D('gainloop', start, stop)``.

    Program flow per sweep point:
      1. Play ``ge_pi_pulse`` (prepare |e>).
      2. ``delay_auto`` until completion.
      3. Play ``ef_pi_pulse`` (prepare |f>).
      4. ``delay_auto`` until completion.
      5. Play the f-h pulse ``qubit_pulse`` with *swept gain*.
      6. ``delay_auto`` to the end of the f-h pulse.
      7. Play the readout ``res_pulse`` on ``res_ch``.
      8. Assert acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment or driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, waveforms, and the gain sweep.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit
            MUX frequencies, gains, and phases (e-f manifold settings).
          - Declare readout channels in ``ro_ch`` with lengths and demod phases.
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``geramp`` -->  ``ge_pi_pulse`` at ``qubit_freq_ge`` with fixed gain ``pi_amp``.
            * ``eframp`` -->  ``ef_pi_pulse`` at ``qubit_freq_ef`` with fixed gain ``pi_ef_amp``.
            * ``ramp``   -->  ``qubit_pulse`` at ``qubit_freq_fh`` with *swept* gain.
          - Create the loop ``"gainloop"`` with ``steps`` iterations.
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


        self.add_gauss(ch=qubit_ch, name="ramp", sigma=cfg['sigma_fh'], length=cfg['sigma_fh'] * 4, even_length=False)
        self.add_pulse(ch=qubit_ch, name="qubit_pulse",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['qubit_freq_fh'],
                       phase=cfg['qubit_phase'],
                       gain=QickSweep1D('gainloop', cfg['start'], cfg['stop']),
                       )

        self.add_loop("gainloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the amplitude-sweep sequence and trigger readout.

        Sequence:
          1) ``ge_pi_pulse`` on ``qubit_ch`` (prepare |e>)
          2) ``delay_auto`` until completion
          3) ``ef_pi_pulse`` on ``qubit_ch`` (prepare |f>)
          4) ``delay_auto`` until completion
          5) ``qubit_pulse`` on ``qubit_ch`` (f-h drive; *gain set by current sweep*)
          6) ``delay_auto`` to sequence end
          7) ``res_pulse`` on ``res_ch`` (probe)
          8) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
.
        """
        self.pulse(ch=self.cfg["qubit_ch"], name="ge_pi_pulse", t=0)  # play pulse
        self.delay_auto(0.0)
        self.pulse(ch=self.cfg["qubit_ch"], name="ef_pi_pulse", t=0)  # play pulse
        self.delay_auto(0.0)
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse", t=0) #  play pulse: variable-gain fh pi
        self.delay_auto(t=0.0, tag='waiting') #wait
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0) #probe pulse
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])