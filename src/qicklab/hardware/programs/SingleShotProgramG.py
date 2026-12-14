"""
SingleShotProgramG.py

Focused on calibrating the single-shot readout to detect the ground state. It gathers baseline ground state data.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as SingleShotProgramG as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class SingleShotProgramG(AveragerProgramV2):
    """
    Run a single-shot measurement sequence for the ground state: no qubit drive,
    just readout. The program configures the readout MUX, registers a constant
    readout pulse, and defines a simple repetition loop (no parameter sweep) to
    collect multiple shots.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Present for API consistency; not used for pulses here.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ge`` (list[float]): Per-qubit readout frequencies for the g-e manifold (MUX config and demod).
      - ``res_gain_ge`` (list[int]): Per-qubit readout gains for the MUX generator.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``steps`` (int): Number of loop iterations (shots) in ``shotloop``.
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.

    Sweep / loop:
      - One loop named ``"shotloop"`` with ``steps`` iterations.
      - No swept bindings; the loop repeats the same sequence to acquire single-shot data.

    Program flow per loop iteration:
      1. ``delay_auto`` with 0.0 (no tag).
      2. Play the readout ``res_pulse`` on ``res_ch``.
      3. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, register the readout pulse, and create the
        shot repetition loop.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ge``, ``res_gain_ge``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with length ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``, masked by ``list_of_all_qubits``.
          - Create the loop ``"shotloop"`` with ``steps`` iterations (no sweep variables).
        """
        ro_chs = cfg['ro_ch']
        gen_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        self.declare_gen(ch=gen_ch, nqz=cfg['nqz_res'], ro_ch=ro_chs[0],
                         mux_freqs=cfg['res_freq_ge'],
                         mux_gains=cfg['res_gain_ge'],
                         mux_phases=cfg['res_phase'],
                         mixer_freq=cfg['mixer_freq'])

        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=gen_ch)

        self.add_pulse(ch=gen_ch, name="res_pulse",
                       style="const",
                       length=cfg["res_length"],
                       mask=cfg["list_of_all_qubits"],
                       )
        # >TODO< figure out where this loop is and add it here
        self.add_loop("shotloop", cfg["steps"])  # number of total shots

    def _body(self, cfg):
        """
        Play one single-shot ground-state iteration and trigger readout.

        Sequence:
          1) ``delay_auto`` with 0.0 (no tag)
          2) ``res_pulse`` on ``res_ch`` (probe)
          3) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.delay_auto(0.0)
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0)  # play probe pulse
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
        # relax delay ...
