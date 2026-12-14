"""
T1GEProgram.py

This runs the standard T1 relaxation time flip-and-wait sequence for the g-e transition. Use this to determine how long the qubit remains excited.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as T1GEProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class T1GEProgram(AveragerProgramV2):
    """
    Run a T1 experiment on the g-e manifold: prepare ``|e>`` with a g-e pi
    pulse, **wait** for a variable delay, and then read out. The program
    configures the readout MUX, builds the qubit/readout pulses, and defines a
    single 1-D sweep over the inter-pulse wait time.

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
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``nqz_qubit`` (int): Qubit Nyquist zone.
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency.
      - ``sigma`` (int): Width for the Gaussian envelope used by the g-e pi pulse.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pulse.
      - ``qubit_phase`` (float): Phase used for the qubit pulse.
      - ``pi_amp`` (int/float): Gain for the g-e pi pulse.
      - ``start`` (int/float): Start value for the variable wait time sweep.
      - ``stop`` (int/float): Stop value for the variable wait time sweep.
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior per ``QickSweep1D``).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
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
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ge``, ``res_gain_ge``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with length ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``, masked by ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ramp`` (Gaussian) --> ``qubit_pulse`` (arb) at ``qubit_freq_ge`` with phase ``qubit_phase`` and gain ``pi_amp``.
          - Create the loop ``"waitloop"`` with ``steps`` iterations.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        cfg['wait_time'] = QickSweep1D('waitloop', cfg['start'], cfg['stop'])

        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_ch[0],
                         mux_freqs=cfg['res_freq_ge'],
                         mux_gains=cfg['res_gain_ge'],
                         mux_phases=cfg['res_phase'],
                         mixer_freq=cfg['mixer_freq'])
        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=res_ch)

        self.add_pulse(ch=res_ch, name="res_pulse",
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
        self.add_loop("waitloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the T1 g-e sequence and trigger readout.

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
