"""
T1LongitudinalZenoGEProgram.py

This monitors qubit decay with repeated weak readouts. It checks if observing the qubit affects the relaxation rate.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as T1LongitudinalZenoGEProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class T1LongitudinalZenoGEProgram(AveragerProgramV2):
    """
    Run a T1 experiment on the g-e manifold with an optional longitudinal
    Zeno tone configured in the readout MUX. The program configures the readout
    MUX (including a dedicated Zeno mask entry), builds the g-e pi pulse and
    readout pulse, and defines a single 1-D sweep over the wait time between
    excitation and readout.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_qze`` (list[float]): Per-qubit MUX frequencies used for the Zeno configuration.
      - ``res_gain_qze`` (list[int]): Per-qubit MUX gains for the Zeno configuration.
      - ``res_phase_qze`` (list[float]): Per-qubit MUX phases for the Zeno configuration.
      - ``res_freq_ge`` (list[float]): Per-qubit readout demod frequencies used in ``declare_readout``.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which readout tones are active.
      - ``qze_mask`` (list[int] or bit-mask): Mask selecting which MUX entry is used for the Zeno tone.
      - ``qubit_length_ge`` (int): Length assigned to the ``qze_pulse`` definition.
      - ``nqz_qubit`` (int): Qubit Nyquist zone.
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency.
      - ``sigma`` (int): Width for the Gaussian envelope used by the g-e pi pulse.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pi pulse.
      - ``qubit_phase`` (float): Phase used for the g-e pi pulse.
      - ``pi_amp`` (int/float): Gain for the g-e pi pulse.
      - ``start`` (int/float): Start value for the variable wait time sweep.
      - ``stop`` (int/float): Stop value for the variable wait time sweep.
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior per ``QickSweep1D``).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``qze_pulse`` (const): Zeno-tone placeholder on ``res_ch``; masked by ``qze_mask`` (registered, not played in ``_body``).
      - ``ramp`` (gauss) --> ``qubit_pulse`` (arb): g-e pi on ``qubit_ch`` at ``qubit_freq_ge`` with fixed ``pi_amp``.

    Sweep / loop:
      - One 1-D loop named ``"waitloop"`` with ``steps`` points.
      - ``wait_time`` is bound to ``QickSweep1D('waitloop', start, stop)`` and used between the g-e pi pulse and readout.

    Program flow per sweep point:
      1. Play ``qubit_pulse`` on ``qubit_ch`` (g-e pi).
      2. ``delay_auto`` with ``t=wait_time + 0.0`` (tag ``'wait'``).
      3. Play the readout ``res_pulse`` on ``res_ch``.
      4. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, waveforms, and the variable-wait sweep.

        Actions:
          - Bind ``wait_time = QickSweep1D('waitloop', start, stop)`` for the inter-pulse delay.
          - Declare the readout MUX generator on ``res_ch`` with Zeno-oriented
            frequencies/gains/phases (``res_freq_qze``, ``res_gain_qze``, ``res_phase_qze``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with length ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register constant pulses on ``res_ch``:
            * ``res_pulse`` (const) masked by ``list_of_all_qubits`` for readout.
            * ``qze_pulse`` (const) masked by ``qze_mask`` as a Zeno-tone placeholder.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ramp`` (Gaussian) --> ``qubit_pulse`` (arb) at ``qubit_freq_ge`` with phase ``qubit_phase`` and gain ``pi_amp``.
          - Create the loop ``"waitloop"`` with ``steps`` iterations.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        cfg['wait_time'] = QickSweep1D('waitloop', cfg['start'], cfg['stop'])

        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_ch[0],
                         mux_freqs=cfg['res_freq_qze'],
                         mux_gains=cfg['res_gain_qze'],  # has 7 values not just 6, extra one for the zeno
                         mux_phases=cfg['res_phase_qze'],
                         mixer_freq=cfg['mixer_freq'])

        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=res_ch)

        self.add_pulse(ch=res_ch, name="res_pulse",
                       style="const",
                       length=cfg["res_length"],
                       mask=cfg["list_of_all_qubits"],
                       )

        self.add_pulse(ch=res_ch, name="qze_pulse",
                       style="const",
                       length=cfg['qubit_length_ge'] ,
                       mask=cfg["qze_mask"],
                       )

        self.declare_gen(ch=qubit_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])
        self.add_gauss(ch=qubit_ch, name="ramp", sigma=cfg['sigma'], length=cfg['sigma'] * 4, even_length=False)
        self.add_pulse(ch=qubit_ch, name="qubit_pulse",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['qubit_freq_ge'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_amp'],
                       )

        self.add_loop("waitloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the longitudinal-Zeno T1 sequence and trigger readout.

        Sequence:
          1) ``qubit_pulse`` on ``qubit_ch`` (g-e pi)
          2) ``delay_auto`` with t=``wait_time + 0.0`` (tag ``'wait'``)
          3) ``res_pulse`` on ``res_ch`` (probe)
          4) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse", t=0)  # play probe pulse

        self.delay_auto(cfg['wait_time'] + 0.0, tag='wait')  # wait_time after last pulse
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0)
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
