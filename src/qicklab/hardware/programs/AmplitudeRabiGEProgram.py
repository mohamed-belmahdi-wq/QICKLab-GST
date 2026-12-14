"""
AmplitudeRabiGEProgram.py

This runs the classic amplitude Rabi sweep for the g-e transition. It is used for regular calibration of pi-pulses.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as AmplitudeRabiGEProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class AmplitudeRabiGEProgram(AveragerProgramV2):
    """
    Run an amplitude Rabi experiment on the |g>--> |e> transition by sweeping the
    qubit-drive amplitude (gain). The program configures the readout MUX, builds
    the qubit/resonator waveforms, and defines a single 1-D sweep over the g-e
    pulse gain.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ge`` (list[float]): Per-qubit readout frequencies corresponding to the g-e transition.
      - ``res_gain_ge`` (list[int]): Per-qubit readout gains corresponding to the g-e transition.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``nqz_qubit`` (int): Qubit Nyquist zone.
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency.
      - ``sigma`` (int): width of the g-e pulse.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pulse.
      - ``qubit_phase`` (float): Phase used for the g-e pulse.
      - ``start`` (int/float): Start gain for the amplitude sweep.
      - ``stop`` (int/float): Stop gain for the amplitude sweep.
      - ``steps`` (int): Number of sweep points between ``start`` and ``stop`` (inclusive behavior per ``QickSweep1D``).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``ramp`` (gauss) -->  ``qubit_pulse`` (arb): g-e drive on ``qubit_ch`` with *swept* gain.

    Sweep / loop:
      - One 1-D loop named ``"gainloop"`` with ``steps`` points.
      - ``qubit_pulse gain`` is bound to ``QickSweep1D('gainloop', start, stop)``.

    Program flow per sweep point:
      1. Play ``qubit_pulse`` on ``qubit_ch`` (g-e drive; *gain set by current sweep*).
      2. ``delay_auto`` until the pulse completes.
      3. Play the readout ``res_pulse`` on ``res_ch``.
      4. Trigger the dat acquisition to start with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, waveforms, and the gain sweep.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies, gains, and phases (g-e manifold settings).
          - Declare readout channels in ``ro_ch`` with lengths and demod phases.
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ramp`` (Gaussian) -->  ``qubit_pulse`` at ``qubit_freq_ge`` with
              *swept* gain via ``QickSweep1D``.
          - Create the loop ``"gainloop"`` with ``steps`` iterations.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        # Define a generator for the readout pulses with the gains, phases, and mixer/mux frequencies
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
        # Add a gaussian envolope for the pulse shape with wdith sigma and total length 4sigma
        self.add_gauss(ch=qubit_ch, name="ramp", sigma=cfg['sigma'], length=cfg['sigma'] * 4, even_length=False)
        # Add a pulse configuration to store in the hardware so you can just trigger it later on
        # Tell it to shape the pulse with the gaussian pulse we just defined as 'ramp'. then set the feq/phase/gain
        self.add_pulse(ch=qubit_ch, name="qubit_pulse",
                       style="arb",
                       envelope="ramp",
                       freq=cfg['qubit_freq_ge'],
                       phase=cfg['qubit_phase'],
                       gain=QickSweep1D('gainloop', cfg['start'], cfg['stop']),
                       )
        # Make a loop that interates over different pulse amplitudes/gains, this wil be used for the qubit pump, and rabi later
        self.add_loop("gainloop", cfg["steps"])

    def _body(self, cfg):
        """
        Play one iteration of the amplitude-sweep sequence and trigger readout.

        Sequence:
          1) ``qubit_pulse`` on ``qubit_ch`` (g-e drive; *gain set by current sweep*)
          2) ``delay_auto`` until completion
          3) ``res_pulse`` on ``res_ch`` (probe)
          4) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        # Here we define a sequence of operations that we will use for each iteration of the loop
        # Drive the qubit:
        self.pulse(ch=self.cfg["qubit_ch"], name="qubit_pulse", t=0)
        # Delay
        self.delay_auto(t=0.0, tag='waiting')
        # Readout pulse to look at qubit state
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0)
        # Trigger the readout channels to start collecting the data
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])