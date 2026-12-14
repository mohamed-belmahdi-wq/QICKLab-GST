"""
T1FHProgram.py

This runs the standard pulse wait-and-measure sequence to find the T1 for the f-h transition. It monitors how those energy states decay.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as T1FHProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class T1FHProgram(AveragerProgramV2):
    """
    Run a T1 experiment starting from the h state: prepare ``|h>`` using
    sequential g-e, e-f, and f-h pi pulses, **wait** for a variable delay,
    then map back down with e-f and g-e pi pulses and read out on the e-f
    manifold. The program configures the readout MUX, builds the
    qubit/resonator pulses, and defines a single 1-D sweep over the inter-pulse
    wait time.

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
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pulse.
      - ``qubit_phase`` (float): Phase used for the qubit pulses.
      - ``pi_amp`` (int/float): Gain for the g-e pi pulse.
      - ``sigma_ef`` (int): Width for the Gaussian envelope used by the e-f pi pulse.
      - ``qubit_freq_ef`` (float): Drive frequency for the e-f pulse.
      - ``pi_ef_amp`` (int/float): Gain for the e-f pi pulse.
      - ``sigma_fh`` (int): Width for the Gaussian envelope used by the f-h pi pulse.
      - ``qubit_freq_fh`` (float): Drive frequency for the f-h pulse.
      - ``pi_fh_amp`` (int/float): Gain for the f-h pi pulse.
      - ``start`` (int/float): Start value for the variable wait time sweep.
      - ``stop`` (int/float): Stop value for the variable wait time sweep.
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior per ``QickSweep1D``).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``ge_ramp`` (gauss) --> ``ge_qubit_pulse`` (arb): g-e pi on ``qubit_ch`` at ``qubit_freq_ge`` with fixed ``pi_amp``.
      - ``ramp`` (gauss) --> ``ef_qubit_pulse`` (arb): e-f pi on ``qubit_ch`` at ``qubit_freq_ef`` with fixed ``pi_ef_amp``.
      - ``ramp`` (gauss) --> ``fh_qubit_pulse`` (arb): f-h pi on ``qubit_ch`` at ``qubit_freq_fh`` with fixed ``pi_fh_amp``.

    Sweep / loop:
      - One 1-D loop named ``"waitloop"`` with ``steps`` points.
      - The variable ``wait_time`` is bound to ``QickSweep1D('waitloop', start, stop)`` and used after f-h excitation.

    Program flow per sweep point:
      1. Play ``ge_qubit_pulse`` on ``qubit_ch`` (prepare ``|e>``).
      2. ``delay_auto`` with t=0.0 (tag ``'waiting after ge drive'``).
      3. Play ``ef_qubit_pulse`` on ``qubit_ch`` (promote to ``|f>``).
      4. ``delay_auto`` with t=0.0 (tag ``'waiting after ef drive'``).
      5. Play ``fh_qubit_pulse`` on ``qubit_ch`` (promote to ``|h>``).
      6. ``delay_auto`` with t=wait_time + 0.0 (tag ``'wait'``).
      7. Play ``ef_qubit_pulse`` on ``qubit_ch`` (map ``|f>`` to ``|e>``).
      8. ``delay_auto`` with t=0.0 (tag ``'waiting after fe drive'``).
      9. Play ``ge_qubit_pulse`` on ``qubit_ch`` (map ``|e>`` to ``|g>``).
      10. ``delay_auto`` with t=0.0 (tag ``'waiting after eg drive'``).
      11. Play the readout ``res_pulse`` on ``res_ch``.
      12. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, waveforms, and the variable-wait sweep.

        Actions:
          - Bind ``wait_time = QickSweep1D('waitloop', start, stop)`` for the inter-pulse delay.
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ef``, ``res_gain_ef``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ef`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``, masked by ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ge_ramp`` (Gaussian) --> ``ge_qubit_pulse`` at ``qubit_freq_ge`` with phase ``qubit_phase`` and gain ``pi_amp``.
            * ``ramp`` (Gaussian) --> ``ef_qubit_pulse`` at ``qubit_freq_ef`` with phase ``qubit_phase`` and gain ``pi_ef_amp``.
            * ``ramp`` (Gaussian) --> ``fh_qubit_pulse`` at ``qubit_freq_fh`` with phase ``qubit_phase`` and gain ``pi_fh_amp``.
          - Create the loop ``"waitloop"`` with ``steps`` iterations.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        cfg['wait_time'] = QickSweep1D('waitloop', cfg['start'], cfg['stop'])  # >TODO< Make sure this is the right place to put this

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

        #normal w01 pulse
        self.add_gauss(ch=qubit_ch, name="ge_ramp", sigma=cfg['sigma'], length=cfg['sigma'] * 4, even_length=False)
        self.add_pulse(ch=qubit_ch, name="ge_qubit_pulse",
                       style="arb",
                       envelope="ge_ramp",
                       freq=cfg['qubit_freq_ge'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_amp'],
                       )
        #w12 pulse now
        self.add_gauss(ch=qubit_ch, name="ramp", sigma=cfg['sigma_ef'], length=cfg['sigma_ef'] * 4, even_length=False)
        self.add_pulse(ch=qubit_ch, name="ef_qubit_pulse",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['qubit_freq_ef'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_ef_amp'],
                       )
        self.add_gauss(ch=qubit_ch, name="ramp", sigma=cfg['sigma_fh'], length=cfg['sigma_fh'] * 4, even_length=False)
        self.add_pulse(ch=qubit_ch, name="fh_qubit_pulse",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['qubit_freq_fh'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_fh_amp'],
                       )

        self.add_loop("waitloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the T1 h-prepared sequence and trigger readout.

        Sequence:
          1) ``ge_qubit_pulse`` on ``qubit_ch`` (g-e pi)
          2) ``delay_auto`` with t=0.0 (tag ``'waiting after ge drive'``)
          3) ``ef_qubit_pulse`` on ``qubit_ch`` (e-f pi)
          4) ``delay_auto`` with t=0.0 (tag ``'waiting after ef drive'``)
          5) ``fh_qubit_pulse`` on ``qubit_ch`` (f-h pi; prepares ``|h>``)
          6) ``delay_auto`` with t=``wait_time + 0.0`` (tag ``'wait'``)
          7) ``ef_qubit_pulse`` on ``qubit_ch`` (map f to e)
          8) ``delay_auto`` with t=0.0 (tag ``'waiting after fe drive'``)
          9) ``ge_qubit_pulse`` on ``qubit_ch`` (map e to g)
          10) ``delay_auto`` with t=0.0 (tag ``'waiting after eg drive'``)
          11) ``res_pulse`` on ``res_ch`` (probe)
          12) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg["qubit_ch"], name="ge_qubit_pulse", t=0)  # play ge drive pulse
        self.delay_auto(t=0.0, tag='waiting after ge drive')  # Wait a small time after ge drive pulse is complete
        self.pulse(ch=self.cfg["qubit_ch"], name="ef_qubit_pulse", t=0)  # f-e drive pulse
        self.delay_auto(t=0.0, tag='waiting after ef drive')  # Wait a small time after ge drive pulse is complete
        self.pulse(ch=self.cfg["qubit_ch"], name="fh_qubit_pulse", t=0)  # fh drive pulse
        self.delay_auto(t=cfg['wait_time'] + 0.0, tag='wait')  # wait some amount of delay_time after driving to f
        self.pulse(ch=self.cfg["qubit_ch"], name="ef_qubit_pulse", t=0)  # ef pulse to flip from f to e
        self.delay_auto(t=0.0, tag='waiting after fe drive')
        self.pulse(ch=self.cfg["qubit_ch"], name="ge_qubit_pulse", t=0)  # play ge drive pulse to flip e to g
        self.delay_auto(t=0.0, tag='waiting after eg drive')  # Wait a small time after ge drive pulse is complete then readout
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0)  #resonator probe pulse
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
