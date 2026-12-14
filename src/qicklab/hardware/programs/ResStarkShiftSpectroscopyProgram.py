"""
ResStarkShiftSpectroscopyProgram.py

This sequence looks at how your readout frequency shifts as you drive the cavity. It maps the resonator's Stark shift.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as ResStarkShiftSpectroscopyProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class ResStarkShiftSpectroscopyProgram(AveragerProgramV2):
    """
    Run a resonator Stark-shift spectroscopy sequence: apply a g-e pi pulse,
    then a dedicated Stark tone on the readout MUX, allow the field to decay,
    and finally read out. This configures Stark-specific MUX tones, registers
    readout, and plays a fixed g-e pi on the qubit channel. No parameter sweeps
    or loops are defined in this program.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator (also used for the Stark tone).
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_stark`` (list[float]): MUX frequencies used during the Stark tone.
      - ``res_gain_stark`` (list[int] or int): MUX gains used during the Stark tone.
      - ``res_phase_stark`` (list[float]): MUX phases used during the Stark tone.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_freq_ge`` (list[float]): Per-qubit readout demod frequencies used in ``declare_readout``.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``res_length`` (int): Length of the readout pulse.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which MUX tone(s) are active for readout.
      - ``stark_length`` (int): Length of the Stark tone pulse.
      - ``stark_mask`` (list[int] or bit-mask): Mask selecting which MUX tone(s) carry the Stark tone.
      - ``nqz_qubit`` (int): Qubit Nyquist zone.
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency.
      - ``sigma`` (int): Width for the Gaussian envelope used by the g-e pi pulse.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pi pulse.
      - ``qubit_phase`` (float): Phase used for the g-e pi pulse.
      - ``pi_amp`` (int/float): Gain for the g-e pi pulse.
      - ``readout_pulse_delay`` (int/float): Additional delay after Stark completion before readout.
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``stark_tone`` (const): Stark pulse on ``res_ch`` with length ``stark_length``; masked by ``stark_mask``.
      - ``readout_pulse`` (const): Readout pulse on ``res_ch`` with length ``res_length``; masked by ``list_of_all_qubits``.
      - ``ramp`` (gauss) --> ``qubit_pulse`` (arb): g-e pi on ``qubit_ch`` at ``qubit_freq_ge`` with fixed ``pi_amp``.

    Sweep / loop:
      - No explicit sweeps or loops in this program.

    Program flow per iteration:
      1. Play ``qubit_pulse`` on ``qubit_ch`` (g-e pi).
      2. ``delay_auto`` until completion (tag ``'wait pi'``).
      3. Play ``stark_tone`` on ``res_ch``.
      4. ``delay_auto`` until completion (tag ``'wait stark'``).
      5. ``delay`` for ``readout_pulse_delay`` (allow resonator to return to vacuum).
      6. Play ``readout_pulse`` on ``res_ch``.
      7. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources and register Stark/readout/qubit pulses.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with Stark-specific
            freqs ``res_freq_stark``, gains ``res_gain_stark``, phases ``res_phase_stark``,
            and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register constant readout pulses on ``res_ch``:
            * ``stark_tone`` (const) with length ``stark_length`` and mask ``stark_mask``.
            * ``readout_pulse`` (const) with length ``res_length`` and mask ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ramp`` (Gaussian) --> ``qubit_pulse`` (arb) at ``qubit_freq_ge`` with
              phase ``qubit_phase`` and gain ``pi_amp`` (g-e pi).
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_ch[0],
                         mux_freqs=cfg['res_freq_stark'],
                         mux_gains=cfg['res_gain_stark'],
                         mux_phases=cfg['res_phase_stark'],
                         mixer_freq=cfg['mixer_freq'])
        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=res_ch)

        self.add_pulse(ch=res_ch, name="stark_tone",
                               style="const",
                               length=cfg['stark_length'],
                               mask=cfg["stark_mask"],
                               )

        self.add_pulse(ch=res_ch, name="readout_pulse",
                               style="const",
                               length=cfg['res_length'],
                               mask=cfg["list_of_all_qubits"],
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

    def _body(self, cfg):
        """
        Play one Stark-shift spectroscopy iteration and trigger readout.

        Sequence:
          1) ``qubit_pulse`` on ``qubit_ch`` (g-e pi)
          2) ``delay_auto`` until completion (tag ``'wait pi'``)
          3) ``stark_tone`` on ``res_ch``
          4) ``delay_auto`` until completion (tag ``'wait stark'``)
          5) ``delay`` for ``readout_pulse_delay`` (no tag)
          6) ``readout_pulse`` on ``res_ch`` (probe)
          7) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=cfg['qubit_ch'], name="qubit_pulse", t=0)  # play qubit pi pulse
        self.delay_auto(t=0.0, tag='wait pi')  # wait for qubit pi pulse to finish
        self.pulse(ch=self.cfg['res_ch'], name="stark_tone", t=0)  # play stark tone
        self.delay_auto(t=0.0, tag='wait stark')  # wait for stark tone to finish
        self.delay(t=cfg['readout_pulse_delay']) #wait for resonator to return to vacuum
        self.pulse(ch=cfg['res_ch'], name="readout_pulse", t=0)  # play readout pulse
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])  # get readout
