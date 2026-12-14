"""
StarkShift2DProgram.py

This applies different readout powers and checks how the qubit frequency shifts in response. It generates a 2D map of the qubit's Stark shift behaviors.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as StarkShift2DProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class StarkShift2DProgram(AveragerProgramV2):
    """
    Run a 2-D Stark-shift experiment: apply a Stark tone on a separate
    generator channel while **sweeping its gain** and **sweeping the qubit
    probe frequency**. The program configures readout, registers the Stark and
    readout pulses on the readout generator, registers a constant qubit probe
    pulse with a swept frequency, and defines two nested 1-D loops: an outer
    gain loop for the Stark tone and an inner frequency loop for the qubit
    probe.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator (also used to emit the readout pulse).
      - ``qubit_ch`` (int): Generator channel driving the qubit probe pulse.
      - ``qubit_ampl_ch`` (int): Generator channel carrying the Stark tone.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ge`` (list[float]): Per-qubit readout demod frequencies used in ``declare_readout``.
      - ``res_gain_ge`` (list[int]): Per-qubit readout gains for the MUX generator.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Length of the readout pulse.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting active readout tones.
      - ``nqz_qubit`` (int): Qubit Nyquist zone (used for both qubit and Stark generators).
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency (used for both qubit and Stark generators).
      - ``stark_length`` (int): Length of the Stark tone.
      - ``qubit_freq_ge`` (float): Base qubit frequency around which the probe is swept and to which the Stark detuning is applied.
      - ``detuning`` (float): Frequency offset added to ``qubit_freq_ge`` for the Stark tone carrier.
      - ``start_gain`` (int/float): Start Stark-tone gain for the outer sweep.
      - ``end_gain`` (int/float): Stop Stark-tone gain for the outer sweep.
      - ``gain_steps`` (int): Number of points in the outer gain sweep (loop ``gain_loop``).
      - ``qubit_length_ge`` (int): Length of the constant qubit probe pulse.
      - ``start_freq`` (float): Start offset added to ``qubit_freq_ge`` for the inner frequency sweep.
      - ``end_freq`` (float): Stop offset added to ``qubit_freq_ge`` for the inner frequency sweep.
      - ``qubit_gain_ge`` (int/float): Gain for the qubit probe pulse.
      - ``qubit_pulse_steps`` (int): Number of points in the inner frequency sweep (loop ``qubit_pulse_loop``).
      - ``qubit_pulse_delay`` (int/float): Delay (from Stark start) before firing the qubit probe pulse.
      - ``readout_pulse_delay`` (int/float): Additional delay after Stark completion before readout.
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``readout_pulse`` (const): Readout pulse on ``res_ch`` with length ``res_length``; masked by ``list_of_all_qubits``.
      - ``stark_tone`` (const): Stark pulse on ``qubit_ampl_ch`` with length ``stark_length``,
        ``freq = qubit_freq_ge + detuning``, and *swept gain* via ``gain_loop``.
      - ``qubit_pulse`` (const): Qubit probe on ``qubit_ch`` with fixed ``length=qubit_length_ge``, ``phase=0``,
        ``gain=qubit_gain_ge``, and *swept freq* via ``qubit_pulse_loop`` around ``qubit_freq_ge``.

    Sweep / loop:
      - Outer 1-D loop ``"gain_loop"`` with ``gain_steps`` points:
        ``stark_tone gain = QickSweep1D('gain_loop', start_gain, end_gain)``.
      - Inner 1-D loop ``"qubit_pulse_loop"`` with ``qubit_pulse_steps`` points:
        ``qubit_pulse freq = QickSweep1D('qubit_pulse_loop', qubit_freq_ge + start_freq, qubit_freq_ge + end_freq)``.

    Program flow per (outer gain, inner freq) sweep point:
      1. Play ``stark_tone`` on ``qubit_ampl_ch`` at t=0 (gain set by current outer-loop point).
      2. Play ``qubit_pulse`` on ``qubit_ch`` at t=``qubit_pulse_delay`` (frequency set by current inner-loop point).
      3. ``delay`` for ``stark_length + readout_pulse_delay`` (no tag).
      4. Play ``readout_pulse`` on ``res_ch`` at t=0.
      5. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources and the 2-D (gain x frequency) sweeps.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            freqs/gains/phases (``res_freq_ge``, ``res_gain_ge``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with length ``res_length`` and demod phases ``ro_phase``
            at freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register constant readout ``readout_pulse`` on ``res_ch`` masked by ``list_of_all_qubits``.
          - Declare the Stark generator on ``qubit_ampl_ch`` and create:
            * ``stark_tone`` (const) with length ``stark_length``, ``freq = qubit_freq_ge + detuning``,
              and *swept* ``gain`` via ``QickSweep1D('gain_loop', start_gain, end_gain)``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``qubit_pulse`` (const) with length ``qubit_length_ge``, phase 0, gain ``qubit_gain_ge``,
              and *swept* ``freq`` via
              ``QickSweep1D('qubit_pulse_loop', qubit_freq_ge + start_freq, qubit_freq_ge + end_freq)``.
          - Create the loops: outer ``"gain_loop"`` with ``gain_steps`` points, and inner
            ``"qubit_pulse_loop"`` with ``qubit_pulse_steps`` points.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']
        stark_ch = cfg['qubit_ampl_ch']

        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_ch[0],
                         mux_freqs=cfg['res_freq_ge'],  # res of interest frequency at QubitIndex and 7
                         mux_gains=cfg['res_gain_ge'],  # readout gain, stark gain
                         mux_phases=cfg['res_phase'],  # res of interest phase repeated at QubitIndex and 7
                         mixer_freq=cfg['mixer_freq'])
        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=res_ch)

        self.add_pulse(ch=res_ch, name="readout_pulse",
                       style="const",
                       length=cfg['res_length'],
                       mask=cfg['list_of_all_qubits'], #only play readout tone
                       )

        self.declare_gen(ch=stark_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])
        self.add_pulse(ch=stark_ch, name="stark_tone", ro_ch=ro_ch[0],
                       style="const",
                       length=cfg['stark_length'],
                       freq=cfg['qubit_freq_ge'] + cfg['detuning'],
                       phase=0,
                       gain=QickSweep1D("gain_loop",cfg["start_gain"], cfg["end_gain"]),
                       )

        self.declare_gen(ch=qubit_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])

        self.add_pulse(ch=qubit_ch, name="qubit_pulse", ro_ch=ro_ch[0],
                       style="const",
                       length=cfg['qubit_length_ge'],
                       freq=QickSweep1D("qubit_pulse_loop", cfg["qubit_freq_ge"] + cfg["start_freq"], cfg["qubit_freq_ge"] + cfg["end_freq"]),
                       phase=0,
                       gain=cfg['qubit_gain_ge'],
                       )

        self.add_loop("gain_loop", cfg["gain_steps"])
        self.add_loop("qubit_pulse_loop", cfg["qubit_pulse_steps"]) #inner loop

    def _body(self, cfg):
        """
        Play one (gain, freq) iteration of the Stark-shift 2-D sweep and
        trigger readout.

        Sequence:
          1) ``stark_tone`` on ``qubit_ampl_ch`` at t=0 (gain set by outer loop)
          2) ``qubit_pulse`` on ``qubit_ch`` at t=``qubit_pulse_delay`` (freq set by inner loop)
          3) ``delay`` for ``stark_length + readout_pulse_delay`` (no tag)
          4) ``readout_pulse`` on ``res_ch`` at t=0
          5) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg['qubit_ampl_ch'], name="stark_tone", t=0)  # play stark tone
        self.pulse(ch=cfg['qubit_ch'], name="qubit_pulse", t=cfg['qubit_pulse_delay']) #play qubit pulse with delay
        self.delay(t=cfg['stark_length'] + cfg['readout_pulse_delay']) #wait for stark tone to finish and for resonator to reach vacuum
        self.pulse(ch=cfg['res_ch'], name="readout_pulse", t=0)
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
