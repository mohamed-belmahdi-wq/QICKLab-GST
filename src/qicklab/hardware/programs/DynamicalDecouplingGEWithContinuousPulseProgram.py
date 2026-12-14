"""
DynamicalDecouplingGEWithContinuousPulseProgram.py

This runs a dynamical decoupling sequence on the g-e transition while keeping a constant background pulse running. It is used to see if coherence times can be extended under continuous drive.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as DynamicalDecouplingGEWithContinuousPulseProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class DynamicalDecouplingGEWithContinuousPulseProgram(AveragerProgramV2):
    """
    Run a g-e dynamical decoupling sequence with a **continuous periodic drive**
    applied on a separate channel during the Ramsey/echo train. The program
    prepares with a pi/2 pulse, inserts a train of pi echoes spaced by a swept
    total wait time, then closes with a phase-advanced pi/2 pulse. A periodic
    ``noise_pulse`` runs concurrently and is explicitly stopped before readout.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``qubit_ampl_ch`` (int): Generator channel for the continuous periodic drive (noise channel).
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ge`` (list[float]): Per-qubit readout frequencies for the g-e manifold (MUX config and demod).
      - ``res_gain_ge`` (list[int]): Per-qubit readout gains for the MUX generator.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``nqz_qubit`` (int): Qubit Nyquist zone.
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency (used for both ``qubit_ch`` and ``qubit_ampl_ch``).
      - ``sigma`` (int): Width for g-e Gaussian envelopes.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pulses.
      - ``qubit_phase`` (float): Base phase used for the g-e pulses and the periodic drive.
      - ``pi_amp`` (int/float): Gain for a pi pulse (pi/2 pulses use ``pi_amp/2``).
      - ``ramsey_freq`` (float): Frequency used to advance the closing pi/2 pulse phase.
      - ``dephasing_rounds_plus_1`` (int): Number of equal delay partitions; number of pi echoes is this value minus 1.
      - ``noise_pulse_len`` (int): Length of the continuous periodic drive window.
      - ``noise_pulse_freq`` (float): Carrier frequency of the periodic drive on ``qubit_ampl_ch``.
      - ``noise_pulse_gain`` (int/float): Gain of the periodic drive.
      - ``start`` (int/float): Start wait_time for the sweep.
      - ``stop`` (int/float): Stop wait_time for the sweep.
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior per ``QickSweep1D``).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``ramp`` (gauss) --> ``qubit_pulse1`` (arb): first pi/2 on ``qubit_ch`` at ``qubit_freq_ge`` with gain ``pi_amp/2``.
      - ``ramp`` (gauss) --> ``qubit_pulse_pi`` (arb): echo pi on ``qubit_ch`` at ``qubit_freq_ge`` with gain ``pi_amp``.
      - ``ramp`` (gauss) --> ``qubit_pulse2`` (arb): final pi/2 on ``qubit_ch`` at ``qubit_freq_ge`` with gain ``pi_amp/2`` and phase advanced by ``wait_time*360*ramsey_freq``.
      - ``noise_pulse`` (const, mode='periodic'): continuous periodic drive on ``qubit_ampl_ch`` with ``noise_pulse_len``, ``noise_pulse_freq``, and ``noise_pulse_gain``.
      - ``stop_periodic_pulse`` (const): zero-gain blip on ``qubit_ampl_ch`` to end the periodic mode.

    Sweep / loop:
      - One 1-D loop named ``"waitloop"`` with ``steps`` points.
      - ``wait_time`` is bound to ``QickSweep1D('waitloop', start, stop)`` (inclusive behavior per ``QickSweep1D``).

    Program flow per sweep point:
      1. Start ``noise_pulse`` on ``qubit_ampl_ch`` (periodic mode).
      2. Play ``qubit_pulse1`` (pi/2) on ``qubit_ch``.
      3. For ``dephasing_rounds_plus_1 - 1`` iterations:
         - ``delay_auto`` for ``wait_time / dephasing_rounds_plus_1`` (tag ``'wait1{idx}'``).
         - Play ``qubit_pulse_pi`` (pi echo) on ``qubit_ch``.
      4. ``delay_auto`` for ``wait_time / dephasing_rounds_plus_1`` (tag ``'wait2'``).
      5. Play ``qubit_pulse2`` (pi/2) on ``qubit_ch`` with phase = ``qubit_phase + wait_time*360*ramsey_freq``.
      6. ``delay_auto`` with default args (no tag).
      7. Play ``stop_periodic_pulse`` on ``qubit_ampl_ch`` to end periodic mode.
      8. ``delay_auto`` with 0.0 (no tag).
      9. Play the readout ``res_pulse`` on ``res_ch``.
      10. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, waveforms, and the wait_time sweep.

        Actions:
          - Bind ``cfg['wait_time']`` to ``QickSweep1D('waitloop', start, stop)``.
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ge``, ``res_gain_ge``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``, masked by ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ramp`` (Gaussian) --> ``qubit_pulse1`` at ``qubit_freq_ge`` with phase ``qubit_phase`` and gain ``pi_amp/2``.
            * ``ramp`` (Gaussian) --> ``qubit_pulse_pi`` at ``qubit_freq_ge`` with phase ``qubit_phase`` and gain ``pi_amp``.
            * ``ramp`` (Gaussian) --> ``qubit_pulse2`` at ``qubit_freq_ge`` with phase
              ``qubit_phase + wait_time*360*ramsey_freq`` and gain ``pi_amp/2``.
          - Declare the periodic-drive generator on ``qubit_ampl_ch`` and create:
            * ``noise_pulse`` (const, mode='periodic') with ``noise_pulse_len``, ``noise_pulse_freq``, ``noise_pulse_gain``.
            * ``stop_periodic_pulse`` (const) with gain 0 and short length to end periodic mode.
          - Create the loop ``"waitloop"`` with ``steps`` iterations.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']
        noise_ch = cfg['qubit_ampl_ch']

        cfg['wait_time'] = QickSweep1D('waitloop', cfg['start'],
                                       cfg['stop'])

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

        self.declare_gen(ch=noise_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq']) #mix_freq? , mixer_freq=cfg['qubit_mixer_freq']
        self.add_pulse(ch=noise_ch, name="noise_pulse",
                       style="const",
                       length=cfg["noise_pulse_len"],
                       freq=cfg['noise_pulse_freq'] ,  # need to add noise_pulse_freq to the config
                       phase=cfg['qubit_phase'],
                       gain=cfg['noise_pulse_gain'],
                       mode='periodic'
                       )
        self.add_pulse(ch=noise_ch, name="stop_periodic_pulse",
                       style="const",
                       length=0.01,
                       freq=cfg['noise_pulse_freq'] ,
                       phase=cfg['qubit_phase'],
                       gain=0
                       )

        self.add_pulse(ch=qubit_ch, name="qubit_pulse1",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['qubit_freq_ge'],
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
                       phase=cfg['qubit_phase'] + cfg['wait_time'] * 360 * cfg['ramsey_freq'],
                       # current phase + time * 2pi * ramsey freq
                       gain=cfg['pi_amp'] / 2,
                       )

        self.add_loop("waitloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the wait_time sweep sequence (dynamical decoupling
        under continuous periodic drive) and trigger readout.

        Sequence:
          1) ``noise_pulse`` on ``qubit_ampl_ch`` (periodic mode begins)
          2) ``qubit_pulse1`` on ``qubit_ch`` (pi/2)
          3) For ``dephasing_rounds_plus_1 - 1`` iterations:
             - ``delay_auto`` for ``wait_time / dephasing_rounds_plus_1`` (tag ``'wait1{idx}'``)
             - ``qubit_pulse_pi`` on ``qubit_ch`` (pi echo)
          4) ``delay_auto`` for ``wait_time / dephasing_rounds_plus_1`` (tag ``'wait2'``)
          5) ``qubit_pulse2`` on ``qubit_ch`` (pi/2; phase advanced by ``wait_time*360*ramsey_freq``)
          6) ``delay_auto`` with default args (no tag)
          7) ``stop_periodic_pulse`` on ``qubit_ampl_ch`` (end periodic mode)
          8) ``delay_auto`` with 0.0 (no tag)
          9) ``res_pulse`` on ``res_ch`` (probe)
          10) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg["qubit_ampl_ch"], name="noise_pulse", t=0)                              # play noise pulse
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse1", t=0)  # play probe pulse after some ramp up time for noise pulse

        for dephasing_round in range(self.cfg["dephasing_rounds_plus_1"] - 1):                         # cant use delay auto because that will wait for the noise pulse to be done which it shouldnt

            self.delay_auto((cfg['wait_time'] / self.cfg["dephasing_rounds_plus_1"]) + 0.0, tag='wait1' + str(dephasing_round))
            self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse_pi", t=0)                            # play pulse

        self.delay_auto((cfg['wait_time'] / self.cfg["dephasing_rounds_plus_1"]) + 0.0, tag='wait2')                                                               # wait_time after last pulse (wait / 2)
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse2", t=0)
        self.delay_auto()
        self.pulse(ch=self.cfg["qubit_ampl_ch"], name="stop_periodic_pulse", t=0)
        self.delay_auto(0.0)                                                                          # wait_time after last pulse
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0)
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
