"""
ResStarkShift2DProgram.py

This maps out how the resonator frequency shifts under different drive powers. It provides a 2D picture of the Stark shift.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as ResStarkShift2DProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class ResStarkShift2DProgram(AveragerProgramV2):
    """
    Run a resonator Stark-shift experiment by applying a dedicated Stark tone
    on the readout generator while **sweeping the qubit drive frequency** for a
    short probe pulse. The program configures a special MUX setting for the
    Stark tone, registers the readout pulse, and defines a single 1-D sweep
    over the qubit probe frequency (inner loop).

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator (also used for Stark tone).
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_stark`` (list[float]): MUX frequencies used during Stark operation.
      - ``stark_gain`` (list[int] or int): MUX gains used during Stark operation.
      - ``res_phase_stark`` (list[float]): MUX phases used during Stark operation.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_freq_ge`` (list[float]): Per-qubit readout demod frequencies used in ``declare_readout``.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``res_length`` (int): Length of the readout pulse.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting active readout tones.
      - ``stark_length`` (int): Length of the Stark tone pulse.
      - ``stark_mask`` (list[int] or bit-mask): Mask selecting which MUX tone(s) carry the Stark tone.
      - ``nqz_qubit`` (int): Qubit Nyquist zone.
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency.
      - ``qubit_length_ge`` (int): Length of the constant qubit probe pulse.
      - ``qubit_freq_ge`` (float): Center frequency around which the qubit probe is swept.
      - ``start_freq`` (float): Start offset added to ``qubit_freq_ge`` for the sweep.
      - ``end_freq`` (float): Stop offset added to ``qubit_freq_ge`` for the sweep.
      - ``qubit_gain_ge`` (int/float): Gain for the qubit probe pulse.
      - ``qubit_pulse_steps`` (int): Number of frequency points in the inner loop.
      - ``qubit_pulse_delay`` (int/float): Delay (relative to the Stark start) before the qubit probe pulse fires.
      - ``readout_pulse_delay`` (int/float): Additional delay after Stark completion before readout.
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``stark_tone`` (const): Stark pulse on ``res_ch`` with length ``stark_length``; masked by ``stark_mask``.
      - ``readout_pulse`` (const): Readout pulse on ``res_ch`` with length ``res_length``; masked by ``list_of_all_qubits``.
      - ``qubit_pulse`` (const): Qubit probe on ``qubit_ch`` with fixed ``length=qubit_length_ge``, ``phase=0``,
        ``gain=qubit_gain_ge``, and *swept freq* around ``qubit_freq_ge``.

    Sweep / loop:
      - One 1-D loop named ``"qubit_pulse_loop"`` with ``qubit_pulse_steps`` points.
      - ``qubit_pulse freq`` is bound to
        ``QickSweep1D('qubit_pulse_loop', qubit_freq_ge + start_freq, qubit_freq_ge + end_freq)``
        (inclusive behavior per ``QickSweep1D``).

    Program flow per sweep point:
      1. Play ``stark_tone`` on ``res_ch`` at ``t=0`` (runs throughout its full length).
      2. Play ``qubit_pulse`` on ``qubit_ch`` at ``t=qubit_pulse_delay`` (frequency set by current sweep).
      3. ``delay`` for ``stark_length + readout_pulse_delay`` (no tag).
      4. Play ``readout_pulse`` on ``res_ch`` at ``t=0``.
      5. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, pulses, and the qubit probe frequency sweep.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with Stark-specific
            MUX settings: freqs ``res_freq_stark``, gains ``stark_gain``,
            phases ``res_phase_stark``, and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases
            ``ro_phase`` at freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register constant pulses on ``res_ch``:
            * ``stark_tone`` with length ``stark_length`` and mask ``stark_mask``.
            * ``readout_pulse`` with length ``res_length`` and mask ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``qubit_pulse`` (const) with length ``qubit_length_ge``, phase 0, gain ``qubit_gain_ge``,
              and *swept* ``freq`` via
              ``QickSweep1D('qubit_pulse_loop', qubit_freq_ge + start_freq, qubit_freq_ge + end_freq)``.
          - Create the loop ``"qubit_pulse_loop"`` with ``qubit_pulse_steps`` iterations.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_ch[0],
                         mux_freqs=cfg['res_freq_stark'], # res of interest frequency at QubitIndex and 7
                         mux_gains=cfg['stark_gain'], # readout gain, stark gain
                         mux_phases=cfg['res_phase_stark'], # res of interest phase repeated at QubitIndex and 7
                         mixer_freq=cfg['mixer_freq'])
        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=res_ch)

        self.add_pulse(ch=res_ch, name="stark_tone",
                       style="const",
                       length=cfg['stark_length'],
                       mask=cfg['stark_mask'], #only play stark tone
                       )

        self.add_pulse(ch=res_ch, name="readout_pulse",
                       style="const",
                       length=cfg['res_length'],
                       mask=cfg['list_of_all_qubits'], #only play readout tone
                       )

        self.declare_gen(ch=qubit_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])
        # self.add_gauss(ch=qubit_ch, name="ramp", sigma=cfg['sigma'], length=cfg['sigma'] * 4, even_length=False)
        # self.add_pulse(ch=qubit_ch, name="qubit_pulse",
        #                style="arb",
        #                envelope="ramp",
        #                freq=QickSweep1D("qubit_pulse_loop", cfg['qubit_freq_ge'] + cfg["start_freq"], cfg['qubit_freq_ge'] + cfg["end_freq"]),
        #                phase=cfg['qubit_phase'],
        #                gain=cfg['pi_amp'],
        #                )

        self.add_pulse(ch=qubit_ch, name="qubit_pulse", ro_ch=ro_ch[0],
                       style="const",
                       length=cfg['qubit_length_ge'],
                       freq=QickSweep1D("qubit_pulse_loop", cfg['qubit_freq_ge'] + cfg["start_freq"], cfg['qubit_freq_ge'] + cfg["end_freq"]),
                       phase=0,
                       gain=cfg['qubit_gain_ge'],
                       )

        self.add_loop("qubit_pulse_loop", cfg["qubit_pulse_steps"]) #inner loop

    def _body(self, cfg):
        """
        Play one iteration of the qubit probe-frequency sweep under Stark drive
        and trigger readout.

        Sequence:
          1) ``stark_tone`` on ``res_ch`` at t=0
          2) ``qubit_pulse`` on ``qubit_ch`` at t=``qubit_pulse_delay`` (swept frequency)
          3) ``delay`` for ``stark_length + readout_pulse_delay`` (no tag)
          4) ``readout_pulse`` on ``res_ch`` at t=0
          5) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg['res_ch'], name="stark_tone", t=0)  # play stark tone
        self.pulse(ch=cfg['qubit_ch'], name="qubit_pulse", t=cfg['qubit_pulse_delay']) #play qubit pulse with delay
        self.delay(t=cfg['stark_length'] + cfg['readout_pulse_delay']) #wait for stark tone to finish and for resonator to reach vacuum
        self.pulse(ch=cfg['res_ch'], name="readout_pulse", t=0)
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
