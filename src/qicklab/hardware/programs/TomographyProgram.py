"""
TomographyProgram.py

This fires off the pulse permutations needed to map out full quantum states. You run this when you're doing state or process tomography.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as TomographyProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2

class TomographyProgram(AveragerProgramV2):
    """
    Run a simple state-tomography preparation on the g-e manifold: apply a pi/2
    pulse, wait for a configurable ``wait_time``, apply a second pi/2 pulse (at
    ``tomography_ge``) with the same base phase, and read out. The program
    configures the readout MUX, builds the qubit/readout pulses, and performs a
    single fixed sequence (no parameter sweep).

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
      - ``sigma`` (int): Width for the Gaussian envelope used by the pi/2 pulses.
      - ``tomography_ge`` (float): Drive frequency for the tomography g-e pulses.
      - ``qubit_phase`` (float): Base phase used for the g-e pulses.
      - ``pi_amp`` (int/float): Gain corresponding to a g-e pi pulse (pi/2 uses ``pi_amp/2``).
      - ``wait_time`` (int/float): Delay between the two pi/2 pulses.
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``ramp`` (gauss) --> ``qubit_pulse1`` (arb): first g-e pi/2 on ``qubit_ch`` at ``tomography_ge`` with gain ``pi_amp/2``.
      - ``ramp`` (gauss) --> ``qubit_pulse2`` (arb): second g-e pi/2 on ``qubit_ch`` at ``tomography_ge`` with gain ``pi_amp/2``.

    Sweep / loop:
      - None. This program does not declare any loops.

    Program flow per sweep point:
      1. Play ``qubit_pulse1`` on ``qubit_ch`` (g-e pi/2).
      2. ``delay_auto`` with ``t=wait_time`` (no tag).
      3. Play ``qubit_pulse2`` on ``qubit_ch`` (g-e pi/2).
      4. ``delay_auto`` with ``t=0.0`` (no tag).
      5. Play the readout ``res_pulse`` on ``res_ch``.
      6. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources and register the tomography pulses.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ge``, ``res_gain_ge``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``res_pulse`` of length ``res_length`` masked by ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ramp`` (Gaussian) --> ``qubit_pulse1`` (pi/2) and
              ``qubit_pulse2`` (pi/2), both at ``tomography_ge`` with phase ``qubit_phase`` and gain ``pi_amp/2``.
          - No loops are created in this program.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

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
        self.add_pulse(ch=qubit_ch, name="qubit_pulse1",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['tomography_ge'] ,
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_amp'] / 2,
                       )

        self.add_pulse(ch=qubit_ch, name="qubit_pulse2",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['tomography_ge'],
                       phase=cfg['qubit_phase'],  # + cfg['wait_time']*360*cfg['ramsey_freq'], # current phase + time * 2pi * ramsey freq #how to do this for tomography?
                       gain=cfg['pi_amp'] / 2,
                      )


    def _body(self, cfg):
        """
        Play one iteration of the tomography sequence and trigger readout.

        Sequence:
          1) ``qubit_pulse1`` on ``qubit_ch`` (g-e pi/2)
          2) ``delay_auto`` with t=``wait_time`` (no tag)
          3) ``qubit_pulse2`` on ``qubit_ch`` (g-e pi/2)
          4) ``delay_auto`` with t=0.0 (no tag)
          5) ``res_pulse`` on ``res_ch`` (probe)
          6) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse1", t=0)  # play probe pulse
        self.delay_auto(cfg['wait_time'])  # wait_time after last pulse
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse2", t=0)  # play probe pulse
        self.delay_auto(0.0)  # wait_time after last pulse
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0)
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
