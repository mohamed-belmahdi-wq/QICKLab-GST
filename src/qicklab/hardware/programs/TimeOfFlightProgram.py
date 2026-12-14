"""
TimeOfFlightProgram.py

This sends a simple pulse through the fridge to measure the round-trip signal delay. It verifies that software delays match physical cables.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as TimeOfFlightProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class TimeOfFlightProgram(AveragerProgramV2):
    """
    Run a simple time-of-flight measurement by immediately asserting the readout
    trigger and playing a constant MUXed readout pulse. The program configures
    the readout MUX and declares a single constant readout pulse; there are no
    qubit pulses or parameter sweeps.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ge`` (list[float]): Per-qubit readout frequencies for the g-e manifold (MUX config and demod).
      - ``res_gain_ge`` (list[int]): Per-qubit readout gains for the MUX generator.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.

    Pulses and envelopes created:
      - ``mymux`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.

    Sweep / loop:
      - None. No parameter sweeps or loops are declared.

    Program flow per sweep point:
      1. ``trigger`` on all ``ro_ch`` with ``t=0`` and ``ddr4=True`` (immediate acquisition).
      2. Play the readout ``mymux`` pulse on ``res_ch``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources and register the constant readout pulse.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ge``, ``res_gain_ge``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``mymux`` of length ``res_length``, masked by ``list_of_all_qubits``.
        """
        ro_chs = cfg['ro_ch']
        gen_ch = cfg['res_ch']

        self.declare_gen(
            ch=gen_ch, nqz=cfg['nqz_res'], ro_ch=ro_chs[0],
            mux_freqs=cfg['res_freq_ge'],
            mux_gains=cfg['res_gain_ge'],
            mux_phases=cfg['res_phase'],
            mixer_freq=cfg['mixer_freq']
        )
        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(
                ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=gen_ch
            )

        self.add_pulse(
            ch=gen_ch, name="mymux",
            style="const",
            length=cfg["res_length"],
            mask=cfg["list_of_all_qubits"],
        )

    def _body(self, cfg):
        """
        Play one iteration of the time-of-flight sequence and trigger readout.

        Sequence:
          1) ``trigger`` on all ``ro_ch`` with ``t=0`` and ``ddr4=True`` (immediate start)
          2) ``mymux`` on ``res_ch`` (probe)
        """
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=0, ddr4=True)
        self.pulse(ch=cfg['res_ch'], name="mymux", t=0)
