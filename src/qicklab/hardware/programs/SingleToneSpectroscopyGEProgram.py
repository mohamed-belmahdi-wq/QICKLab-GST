"""
SingleToneSpectroscopyGEProgram.py

This runs a continuous wave sweep to map out the g-e qubit transition. It provides an alternative way to look at the qubit's resonance.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as SingleToneSpectroscopyGEProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class SingleToneSpectroscopyGEProgram(AveragerProgramV2):
    """
    Run a simple single-tone resonator spectroscopy sequence on the g-e
    readout manifold. The program configures the readout MUX, registers one
    constant readout pulse (``mymux``), and performs a straightforward
    acquire--no parameter sweeps or loops.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per channel/qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ge`` (list[float]): Per-qubit readout frequencies for the g-e manifold (MUX config and demod).
      - ``res_gain_ge`` (list[int]): Per-qubit readout gains for the MUX generator.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Length of the constant readout pulse ``mymux``.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which MUX tones are active.
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``mymux`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.

    Sweep / loop:
      - No explicit sweeps or loops in this program.

    Program flow per iteration:
      1. Issue ``trigger`` with ``ddr4=True`` (onset ``t=trig_time``).
      2. Play ``mymux`` on ``res_ch``.
         (No additional delays/tags used.)

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources and register the constant readout pulse.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with MUX freqs
            ``res_freq_ge``, gains ``res_gain_ge``, phases ``res_phase``, and
            ``mixer_freq`` (``ro_ch`` reference = first element of ``ro_ch``).
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases
            ``ro_phase`` at freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``mymux`` of length ``res_length`` with mask
            ``list_of_all_qubits``.
        """
        ro_chs = cfg['ro_ch']
        res_ch = cfg['res_ch']

        self.declare_gen(
            ch=res_ch,
            nqz=cfg['nqz_res'],
            ro_ch=ro_chs[0],
            mux_freqs=cfg['res_freq_ge'],
            mux_gains=cfg['res_gain_ge'],
            mux_phases=cfg['res_phase'],
            mixer_freq=cfg['mixer_freq']
        )

        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(
                ch=ch,
                length=cfg['res_length'],
                freq=f,
                phase=ph,
                gen_ch=res_ch
            )

        self.add_pulse(
            ch=res_ch,
            name="mymux",
            style="const",
            length=cfg["res_length"],
            mask=cfg["list_of_all_qubits"]
        )

    def _body(self, cfg):
        """
        Play one single-tone spectroscopy iteration and trigger readout.

        Sequence:
          1) ``trigger`` with ``ddr4=True`` on all ``ro_ch`` (onset ``t=trig_time``)
          2) ``mymux`` on ``res_ch`` (readout)
        """
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'], ddr4=True)
        self.pulse(ch=cfg['res_ch'], name="mymux", t=0)
