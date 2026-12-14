"""
LengthRabiGEProgram.py

Instead of changing power, this runs a Rabi sequence by changing how long the pulse lasts. This is another way to calibrate pi-pulses.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as LengthRabiGEProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class LengthRabiGEProgram(AveragerProgramV2):
    """
    Run a length Rabi experiment on the g-e transition by sweeping the
    qubit-drive pulse length. The program configures the readout MUX, builds the
    qubit/resonator pulses, and defines a single 1-D sweep over the g-e pulse
    length.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ge`` (list[float]): Per-qubit readout frequencies for the g-e manifold.
      - ``res_gain_ge`` (list[int]): Per-qubit readout gains for the MUX generator.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``nqz_qubit`` (int): Qubit Nyquist zone.
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pulse.
      - ``qubit_phase`` (float): Phase used for the g-e pulse.
      - ``qubit_gain_ge`` (int/float): Gain used for the g-e pulse.
      - ``start`` (int/float): Start length for the sweep.
      - ``stop`` (int/float): Stop length for the sweep.
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior per ``QickSweep1D``).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``qubit_pulse`` (const): g-e drive on ``qubit_ch`` with swept ``length``, fixed ``freq``, ``phase``, and ``gain``.

    Sweep / loop:
      - One 1-D loop named ``"lenloop"`` with ``steps`` points.
      - ``qubit_pulse length`` is bound to ``QickSweep1D('lenloop', start, stop)`` (inclusive behavior per ``QickSweep1D``).

    Program flow per sweep point:
      1. Play ``qubit_pulse`` on ``qubit_ch`` (g-e drive; length set by current sweep).
      2. ``delay_auto`` with ``t=0`` (tag ``'waiting'``).
      3. Play the readout ``res_pulse`` on ``res_ch``.
      4. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, pulses, and the length sweep.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ge``, ``res_gain_ge``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``, masked by ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``qubit_pulse`` (const) at ``qubit_freq_ge`` with ``qubit_phase`` and ``qubit_gain_ge``,
              and swept ``length`` via ``QickSweep1D('lenloop', start, stop)``.
          - Create the loop ``"lenloop"`` with ``steps`` iterations.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        # Define a generator for the readout pulses with the lens, phases, and mixer/mux frequencies
        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_ch[0],
                         mux_freqs=cfg['res_freq_ge'],
                         mux_gains=cfg['res_gain_ge'],
                         mux_phases=cfg['res_phase'],
                         mixer_freq=cfg['mixer_freq'])
        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            # We have many qubits and many readout channels, so go through all of them and declare a readout for each
            # of them to tell the system how long the readout pulse is and qhat its freq and phase should be
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=res_ch)
        # Configure the hardware to set this sort of pulse that we can trigger later
        # This has a rectangle pulse becuase style="const"
        self.add_pulse(ch=res_ch, name="res_pulse",
                       style="const",
                       length=cfg["res_length"],
                       mask=cfg["list_of_all_qubits"],
                       )
        # Tell the system via another generator how to set up the qubit drive pulse
        self.declare_gen(ch=qubit_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])
        self.add_pulse(ch=qubit_ch, name="qubit_pulse",
                       style="const",
                       length=QickSweep1D('lenloop', cfg['start'], cfg['stop']),
                       freq=cfg['qubit_freq_ge'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['qubit_gain_ge'],
                       )
        self.add_loop("lenloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the length sweep sequence and trigger readout.

        Sequence:
          1) ``qubit_pulse`` on ``qubit_ch`` (g-e drive; swept length)
          2) ``delay_auto`` with t=0 (tag ``'waiting'``)
          3) ``res_pulse`` on ``res_ch`` (probe)
          4) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        #self.send_readoutconfig(ch=cfg['ro_ch'], name="myro", t=0)
        self.pulse(ch=cfg["qubit_ch"], name="qubit_pulse", t=0)  # play probe pulse

        self.delay_auto(t=0, tag='waiting')

        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0)
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
