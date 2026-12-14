"""
OscilliscopeExampleProgram.py

This is a basic program that sends simple pulses out of the board. You can hook it to an oscilloscope to verify that hardware is triggering.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as OscilliscopeExampleProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class OscilliscopeExampleProgram(AveragerProgramV2):
    """
    Simple oscilloscope-style example that configures the readout MUX and plays
    two constant pulses on the readout generator to visualize a time-domain
    response. This program demonstrates declaring MUXed readout, issuing a
    DDR-backed trigger, and sequencing two readout pulses with a short delay.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger.
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_qze`` (list[float]): MUX frequencies used to configure the readout generator.
      - ``res_freq_ge`` (list[float]): Per-qubit readout demod frequencies used in ``declare_readout``.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Length used for the example readout pulses.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which MUX tones are active.

    Pulses and envelopes created:
      - ``mymux`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``mygaus`` (const): Second readout pulse on ``res_ch``; also masked by ``list_of_all_qubits``.

    Sweep / loop:
      - No explicit sweeps or loops in this program.

    Program flow per iteration:
      1. Issue a trigger with ``ddr4=True`` (enables DDR-backed capture if supported).
      2. Play ``mymux`` on ``res_ch``.
      3. ``delay_auto`` with ``t=3`` (tag ``'waiting'``).
      4. Play ``mygaus`` on ``res_ch``.

    Returns:
      - ``None``. I/Q or time-domain data are captured by the QICK readout engines
        and returned by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources and register constant readout pulses.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with MUX freqs
            ``res_freq_qze``, phases ``res_phase``, mixer ``mixer_freq``, and a
            simple MUX gain vector ``[1,0,0,0,0,0,0]`` to select a single tone.
          - Declare readout channels in ``ro_ch`` with a short example length
            (10) and demod phases ``ro_phase`` at freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register two constant readout pulses on ``res_ch``:
            * ``mymux`` (const) with length ``res_length`` and mask ``list_of_all_qubits``.
            * ``mygaus`` (const) with length ``res_length`` and mask ``list_of_all_qubits``.
        """
        ro_chs = cfg['ro_ch']
        gen_ch = cfg['res_ch']

        self.declare_gen(
            ch=gen_ch, nqz=cfg['nqz_res'], ro_ch=ro_chs[0],
            mux_freqs=cfg['res_freq_qze'],
            mux_gains=[1,0,0,0,0,0,0], #need to ramp it up here to see a clean signal
            mux_phases=cfg['res_phase'],
            mixer_freq=cfg['mixer_freq']
        )
        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(
                ch=ch, length=10, freq=f, phase=ph, gen_ch=gen_ch
            )

        self.add_pulse(
            ch=gen_ch, name="mymux",
            style="const",
            length=cfg["res_length"],
            mask=cfg["list_of_all_qubits"],
        )


        self.add_pulse(ch=gen_ch, name="mygaus",
                       style="const",
                       length=cfg["res_length"],
                       mask=cfg["list_of_all_qubits"],
                       )

    def _body(self, cfg):
        """
        Play one oscilloscope-style iteration and trigger readout.

        Sequence:
          1) ``trigger`` with ``ddr4=True`` on all ``ro_ch`` (onset ``t=0``)
          2) ``mymux`` on ``res_ch``
          3) ``delay_auto`` with t=3 (tag ``'waiting'``)
          4) ``mygaus`` on ``res_ch``
        """
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=0, ddr4=True)
        self.pulse(ch=cfg['res_ch'], name="mymux", t=0)
        self.delay_auto(t=3, tag='waiting')
        self.pulse(ch=cfg['res_ch'], name="mygaus", t=0)
