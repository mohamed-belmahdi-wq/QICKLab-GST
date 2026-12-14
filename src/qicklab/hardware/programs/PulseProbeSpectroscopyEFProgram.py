"""
PulseProbeSpectroscopyEFProgram.py

This program runs pulsed spectroscopy to find the current frequency of the e-f transition. It is used to find the next level up after g-e is known.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as PulseProbeSpectroscopyEFProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class PulseProbeSpectroscopyEFProgram(AveragerProgramV2):
    """
    Run an e-f pulse-probe spectroscopy experiment by preparing ``|e>`` with a
    ``pi_ge`` pulse and then probing the e-f transition with a **constant-length**
    pulse whose **frequency is swept**. The program configures the readout MUX,
    builds the qubit/resonator pulses, and defines a single 1-D sweep over the
    e-f probe frequency.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ef`` (list[float]): Per-qubit readout frequencies for the e-f manifold (MUX config and demod).
      - ``res_gain_ef`` (list[int]): Per-qubit readout gains for the MUX generator (e-f settings).
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``nqz_qubit`` (int): Qubit Nyquist zone.
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency.
      - ``sigma`` (int): Width for the Gaussian envelope used by ``pi_ge``.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pulse.
      - ``qubit_phase`` (float): Phase used for the qubit pulses.
      - ``pi_amp`` (int/float): Gain for the ``pi_ge`` pulse.
      - ``qubit_length_ef`` (int): Constant length of the e-f probe pulse.
      - ``qubit_gain_ef`` (int/float): Gain for the e-f probe pulse.
      - ``start`` (int/float): Start frequency for the e-f probe sweep.
      - ``stop`` (int/float): Stop frequency for the e-f probe sweep.
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior per ``QickSweep1D``).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``ramp`` (gauss) --> ``pi_ge`` (arb): g-e pi pulse on ``qubit_ch`` at ``qubit_freq_ge`` with fixed ``pi_amp``.
      - ``qubit_pulse`` (const): e-f probe on ``qubit_ch`` with **swept freq**, fixed ``length=qubit_length_ef``, ``phase=0``, and ``gain=qubit_gain_ef``.

    Sweep / loop:
      - One 1-D loop named ``"freqloop"`` with ``steps`` points.
      - ``qubit_pulse freq`` is bound to ``QickSweep1D('freqloop', start, stop)`` (inclusive behavior per ``QickSweep1D``).

    Program flow per sweep point:
      1. Play ``pi_ge`` on ``qubit_ch`` (prepare ``|e>``).
      2. ``delay_auto`` until completion (tag ``'waiting after pi'``).
      3. Play ``qubit_pulse`` on ``qubit_ch`` (e-f probe; frequency set by current sweep).
      4. ``delay_auto`` until completion (tag ``'waiting'``).
      5. Play the readout ``res_pulse`` on ``res_ch``.
      6. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, pulses, and the e-f probe-frequency sweep.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ef``, ``res_gain_ef``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ef`` (``gen_ch=res_ch``).
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ramp`` (Gaussian) --> ``pi_ge`` at ``qubit_freq_ge`` with phase ``qubit_phase`` and fixed gain ``pi_amp``.
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``, masked by ``list_of_all_qubits``.
          - Create the e-f probe pulse:
            * ``qubit_pulse`` (const) with length ``qubit_length_ef``, phase 0, gain ``qubit_gain_ef``,
              and *swept* ``freq`` via ``QickSweep1D('freqloop', start, stop)``.
          - Create the loop ``"freqloop"`` with ``steps`` iterations.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_ch[0],
                         mux_freqs=cfg['res_freq_ef'],
                         mux_gains=cfg['res_gain_ef'],
                         mux_phases=cfg['res_phase'],
                         mixer_freq=cfg['mixer_freq'])
        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ef'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=res_ch)

        self.declare_gen(ch=qubit_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])

        self.add_gauss(ch=qubit_ch, name="ramp", sigma=cfg['sigma'], length=cfg['sigma'] * 4, even_length=False)
        self.add_pulse(ch=qubit_ch, name="pi_ge",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['qubit_freq_ge'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_amp'],
                       )

        self.add_pulse(ch=res_ch, name="res_pulse",
                       style="const",
                       length=cfg["res_length"],
                       mask=cfg["list_of_all_qubits"],
                       )

        self.add_pulse(ch=qubit_ch, name="qubit_pulse", ro_ch=ro_ch[0],
                       style="const",
                       length=cfg['qubit_length_ef'],
                       freq=QickSweep1D('freqloop', cfg['start'], cfg['stop']),
                       phase=0,
                       gain=cfg['qubit_gain_ef'],
                       )


        self.add_loop("freqloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the e-f probe-frequency sweep and trigger readout.

        Sequence:
          1) ``pi_ge`` on ``qubit_ch`` (prepare ``|e>``)
          2) ``delay_auto`` until completion (tag ``'waiting after pi'``)
          3) ``qubit_pulse`` on ``qubit_ch`` (e-f probe; swept frequency)
          4) ``delay_auto`` until completion (tag ``'waiting'``)
          5) ``res_pulse`` on ``res_ch`` (probe)
          6) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg["qubit_ch"], name="pi_ge", t=0)  # play ge pi pulse
        self.delay_auto(t=0.0, tag='waiting after pi')  # Wait til qubit pulse is done before proceeding
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse", t=0)  # play e-f pulse
        self.delay_auto(t=0.0, tag='waiting')  # Wait til qubit e-f pulse is done before proceeding
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0) #readout
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
