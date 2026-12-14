"""
SingleToneSpectroscopyEFProgram.py

This runs standard continuous wave spectroscopy to find the e-f transition. This is an alternative to pulsed spectroscopy.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as SingleToneSpectroscopyEFProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class SingleToneSpectroscopyEFProgram(AveragerProgramV2):
    """
    Run a simple single-tone spectroscopy sequence: apply a g-e pi pulse and
    then trigger/read out a constant MUX tone (``mymux``). This program
    configures the readout MUX, builds the qubit/readout pulses, and performs
    a straightforward acquire--no parameter sweeps or loops.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ge`` (list[float]): Per-qubit readout frequencies for the g-e manifold (MUX config and demod).
      - ``res_gain_ge`` (list[int]): Per-qubit readout gains for the MUX generator.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length for ``mymux``.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which MUX tones are active.
      - ``nqz_qubit`` (int): Qubit Nyquist zone.
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency.
      - ``sigma`` (int): Width for the Gaussian envelope used by the g-e pulse.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pulse.
      - ``qubit_phase`` (float): Phase for the g-e pulse.
      - ``pi_amp`` (int/float): Gain for the g-e pi pulse.
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``mymux`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``ramp`` (gauss) --> ``qubit_pulse`` (arb): g-e pi on ``qubit_ch`` at ``qubit_freq_ge`` with fixed ``pi_amp``.

    Sweep / loop:
      - No explicit sweeps or loops in this program.

    Program flow per iteration:
      1. Play ``qubit_pulse`` on ``qubit_ch`` (g-e pi).
      2. ``delay_auto`` with 0.0 (no tag).
      3. Issue ``trigger`` with ``ddr4=True`` (onset ``t=trig_time``) for capture.
      4. Play ``mymux`` on ``res_ch`` (readout).

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources and register the g-e/readout pulses.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with MUX freqs
            ``res_freq_ge``, gains ``res_gain_ge``, phases ``res_phase``, and
            ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and
            demod phases ``ro_phase`` at freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``mymux`` of length ``res_length``
            masked by ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ramp`` (Gaussian) --> ``qubit_pulse`` (arb) at ``qubit_freq_ge`` with
              phase ``qubit_phase`` and gain ``pi_amp`` (g-e pi).
        """
        ro_chs = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_chs[0],
                         mux_freqs=cfg['res_freq_ge'],
                         mux_gains=cfg['res_gain_ge'],
                         mux_phases=cfg['res_phase'],
                         mixer_freq=cfg['mixer_freq'])

        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=res_ch)

        self.add_pulse(ch=res_ch, name="mymux",
                       style="const",
                       length=cfg["res_length"],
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
        Play one single-tone spectroscopy iteration and trigger readout.

        Sequence:
          1) ``qubit_pulse`` on ``qubit_ch`` (g-e pi)
          2) ``delay_auto`` with 0.0 (no tag)
          3) ``trigger`` with ``ddr4=True`` on all ``ro_ch`` (onset ``t=trig_time``)
          4) ``mymux`` on ``res_ch`` (readout)
        """
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse", t=0)  # play pi pulse
        self.delay_auto(0.0)  # wait_time after last pulse
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'], ddr4=True)
        self.pulse(ch=cfg['res_ch'], name="mymux", t=0)
