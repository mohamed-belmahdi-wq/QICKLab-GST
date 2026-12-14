"""
T2EchoGEWithContinuousPulse.py

This program puts together a standard Hahn echo sequence on the g-e transition while a constant drive is applied. It helps measure phase coherence while the system is being driven.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as T2EchoGEWithContinuousPulse as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class T2EchoGEWithContinuousPulse(AveragerProgramV2):
    """
    Run a Hahn (spin) echo on the g-e manifold **with a continuous periodic
    noise tone**: start the periodic tone, apply a pi/2 pulse, wait for
    ``wait_time/2``, apply a pi pulse, wait for the remaining ``wait_time/2``,
    apply a final pi/2 with a phase advance proportional to ``wait_time``,
    stop the tone, and read out. The program configures the readout MUX, builds
    the qubit/readout pulses and the periodic noise pulses, and defines a
    single 1-D sweep over the total inter-pulse delay (``wait_time``).

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``qubit_ampl_ch`` (int): Generator channel used for the continuous noise tone.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ge`` (list[float]): Per-qubit readout frequencies for the g-e manifold (MUX config and demod).
      - ``res_gain_ge`` (list[int]): Per-qubit readout gains for the MUX generator.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``nqz_qubit`` (int): Qubit Nyquist zone (used for both qubit and noise generators).
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency (used for both qubit and noise generators).
      - ``sigma`` (int): Width for the Gaussian envelope used by the g-e pulses.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pulses.
      - ``qubit_phase`` (float): Base phase used for the g-e and noise pulses.
      - ``pi_amp`` (int/float): Gain corresponding to a g-e pi pulse (pi/2 uses ``pi_amp/2``).
      - ``ramsey_freq`` (float): Frequency used to advance the phase of the final pi/2 by ``wait_time*360*ramsey_freq``.
      - ``noise_pulse_len`` (int): Length used for the periodic noise pulse segment.
      - ``noise_pulse_freq`` (float): Carrier frequency for the periodic noise pulse.
      - ``noise_pulse_gain`` (int/float): Gain for the periodic noise pulse.
      - ``start`` (int/float): Start value for the total delay sweep (``wait_time``).
      - ``stop`` (int/float): Stop value for the total delay sweep (``wait_time``).
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior per ``QickSweep1D``).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``ramp`` (gauss) --> ``qubit_pulse1`` (arb): first g-e pi/2 on ``qubit_ch`` at ``qubit_freq_ge`` with gain ``pi_amp/2``.
      - ``ramp`` (gauss) --> ``qubit_pulse_pi`` (arb): middle g-e pi on ``qubit_ch`` with gain ``pi_amp``.
      - ``ramp`` (gauss) --> ``qubit_pulse2`` (arb): final g-e pi/2 on ``qubit_ch`` with phase
        ``qubit_phase + wait_time*360*ramsey_freq`` and gain ``pi_amp/2``.
      - ``noise_pulse`` (const, periodic mode): Continuous periodic tone on ``qubit_ampl_ch`` at
        ``noise_pulse_freq`` with gain ``noise_pulse_gain``.
      - ``stop_periodic_pulse`` (const): Zero-gain blip on ``qubit_ampl_ch`` to stop the periodic mode.

    Sweep / loop:
      - One 1-D loop named ``"waitloop"`` with ``steps`` points.
      - ``wait_time`` is bound to ``QickSweep1D('waitloop', start, stop)`` and split as ``wait_time/2`` before/after the pi pulse.

    Program flow per sweep point:
      1. Play ``noise_pulse`` on ``qubit_ampl_ch`` (start periodic mode).
      2. Play ``qubit_pulse1`` on ``qubit_ch`` (g-e pi/2).
      3. ``delay_auto`` with ``t = wait_time/2 + 0.0`` (tag ``'wait1'``).
      4. Play ``qubit_pulse_pi`` on ``qubit_ch`` (g-e pi).
      5. ``delay_auto`` with ``t = wait_time/2 + 0.0`` (tag ``'wait2'``).
      6. Play ``qubit_pulse2`` on ``qubit_ch`` (g-e pi/2 with phase advance).
      7. ``delay_auto`` with ``t = 0.0`` (no tag).
      8. Play ``stop_periodic_pulse`` on ``qubit_ampl_ch`` (stop periodic mode), then ``delay_auto`` with ``t=0.0``.
      9. Play the readout ``res_pulse`` on ``res_ch``.
      10. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, waveforms, the periodic noise, and the
        wait-time sweep.

        Actions:
          - Bind ``wait_time = QickSweep1D('waitloop', start, stop)`` for the total interpulse delay.
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ge``, ``res_gain_ge``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``res_pulse`` of length ``res_length`` masked by ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ramp`` (Gaussian) --> ``qubit_pulse1`` (pi/2), ``qubit_pulse_pi`` (pi), and
              ``qubit_pulse2`` (pi/2 with phase advanced by ``wait_time*360*ramsey_freq``), all at ``qubit_freq_ge``.
          - Declare the noise generator on ``qubit_ampl_ch`` and create:
            * ``noise_pulse`` (const, ``mode='periodic'``) with length ``noise_pulse_len``,
              freq ``noise_pulse_freq``, phase ``qubit_phase``, and gain ``noise_pulse_gain``.
            * ``stop_periodic_pulse`` (const) with tiny length and zero gain to terminate periodic mode.
          - Create the loop ``"waitloop"`` with ``steps`` iterations.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']
        noise_ch = cfg['qubit_ampl_ch']

        cfg['wait_time'] = QickSweep1D('waitloop', cfg['start'], cfg['stop'])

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
        self.add_gauss(ch=qubit_ch, name="ramp", sigma=cfg['sigma'], length=cfg['sigma'] * 4, even_length=False)
        self.add_pulse(ch=qubit_ch, name="qubit_pulse1",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['qubit_freq_ge'] ,
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_amp'] / 2,
                       )

        self.add_pulse(ch=qubit_ch, name="qubit_pulse_pi",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['qubit_freq_ge'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_amp'],
                       )

        self.add_pulse(ch=qubit_ch, name="qubit_pulse2",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['qubit_freq_ge'],
                       phase=cfg['qubit_phase'] + cfg['wait_time']*360*cfg['ramsey_freq'], # current phase + time * 2pi * ramsey freq
                       gain=cfg['pi_amp'] / 2,
                      )
        self.declare_gen(ch=noise_ch, nqz=cfg['nqz_qubit'],
                         mixer_freq=cfg['qubit_mixer_freq'])  # mix_freq? , mixer_freq=cfg['qubit_mixer_freq']
        self.add_pulse(ch=noise_ch, name="noise_pulse",
                       style="const",
                       length=cfg["noise_pulse_len"],
                       freq=cfg['noise_pulse_freq'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['noise_pulse_gain'],
                       mode='periodic'
                       )
        self.add_pulse(ch=noise_ch, name="stop_periodic_pulse",
                       style="const",
                       length=0.01,
                       freq=cfg['noise_pulse_freq'],
                       phase=cfg['qubit_phase'],
                       gain=0
                       )

        self.add_loop("waitloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the Hahn-echo sequence under continuous periodic
        drive and trigger readout.

        Sequence:
          1) ``noise_pulse`` on ``qubit_ampl_ch`` (start periodic mode)
          2) ``qubit_pulse1`` on ``qubit_ch`` (g-e pi/2)
          3) ``delay_auto`` with t=``wait_time/2 + 0.0`` (tag ``'wait1'``)
          4) ``qubit_pulse_pi`` on ``qubit_ch`` (g-e pi)
          5) ``delay_auto`` with t=``wait_time/2 + 0.0`` (tag ``'wait2'``)
          6) ``qubit_pulse2`` on ``qubit_ch`` (g-e pi/2 with phase advance)
          7) ``delay_auto`` with t=0.0 (no tag)
          8) ``stop_periodic_pulse`` on ``qubit_ampl_ch``, then ``delay_auto`` with t=0.0
          9) ``res_pulse`` on ``res_ch`` (probe)
          10) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg["qubit_ampl_ch"], name="noise_pulse", t=0)
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse1", t=0)  # play probe pulse
        self.delay_auto((cfg['wait_time'] / 2) + 0.0, tag='wait1')  # wait_time after last pulse (wait / 2)
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse_pi", t=0)  # play pulse
        self.delay_auto((cfg['wait_time'] / 2) + 0.0, tag='wait2')  # wait_time after last pulse (wait / 2)
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse2", t=0)  # play pulse
        self.delay_auto(0.0)  # wait_time after last pulse
        self.pulse(ch=self.cfg["qubit_ampl_ch"], name="stop_periodic_pulse", t=0)
        self.delay_auto(0.0)
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0)
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
