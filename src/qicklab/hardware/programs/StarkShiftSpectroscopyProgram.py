"""
StarkShiftSpectroscopyProgram.py

This checks how your qubit's frequency shifts depending on how hard you drive the readout cavity. It is used to estimate the number of photons in the cavity.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as StarkShiftSpectroscopyProgram as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class StarkShiftSpectroscopyProgram(AveragerProgramV2):
    """
    Run a Stark-shift spectroscopy sequence: apply a g-e pi pulse, then a
    Stark tone on a dedicated generator channel, allow the field to decay, and
    finally read out. The program configures the readout MUX, registers the
    Stark and readout pulses, and defines a simple loop (named ``gain_loop``)
    that does not bind a sweep variable in firmware.

    This class is the *firmware program* executed on the QICK. It schedules
    pulses and triggers readout; acquisition/averaging and any post-processing
    are handled by the experiment wrapper that runs this program.

    Required configuration keys in ``cfg`` (QICK-native units):
      - ``ro_ch`` (list[int]): Readout channels to integrate/trigger (one per qubit).
      - ``res_ch`` (int): Generator channel driving the readout resonator.
      - ``qubit_ch`` (int): Generator channel driving the qubit.
      - ``qubit_ampl_ch`` (int): Generator channel used for the Stark tone.
      - ``nqz_res`` (int): Readout Nyquist zone.
      - ``res_freq_ge`` (list[float]): Per-qubit readout frequencies for the g-e manifold (MUX config and demod).
      - ``res_gain_ge`` (list[int]): Per-qubit readout gains for the MUX generator.
      - ``res_phase`` (list[float]): Per-qubit phases for the readout MUX generator.
      - ``ro_phase`` (list[float]): Per-qubit demodulation phases for readout channels.
      - ``mixer_freq`` (float): Readout mixer frequency.
      - ``res_length`` (int): Readout pulse length.
      - ``list_of_all_qubits`` (list[int] or bit-mask): Mask selecting which qubits are probed.
      - ``nqz_qubit`` (int): Qubit Nyquist zone (used for both qubit and Stark channels).
      - ``qubit_mixer_freq`` (float): Qubit mixer frequency (used for both qubit and Stark channels).
      - ``sigma`` (int): Width for the Gaussian envelope used by the g-e pi pulse.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pi pulse and base for the Stark carrier.
      - ``qubit_phase`` (float): Phase used for the g-e pi pulse and Stark tone.
      - ``pi_amp`` (int/float): Gain for the g-e pi pulse.
      - ``stark_sigma`` (int): Width for the Gaussian ramps of the Stark flat-top pulse.
      - ``stark_gain`` (int/float): Gain for the Stark tone.
      - ``stark_length`` (int): Total length of the Stark flat-top pulse.
      - ``detuning`` (float): Frequency offset added to ``qubit_freq_ge`` for the Stark carrier.
      - ``readout_pulse_delay`` (int/float): Additional delay after Stark completion before readout.
      - ``gain_steps`` (int): Number of iterations for the loop ``gain_loop`` (no bound sweep in firmware).
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``readout_pulse`` (const): Readout pulse on ``res_ch`` with length ``res_length``; masked by ``list_of_all_qubits``.
      - ``ramp`` (gauss) --> ``qubit_pulse`` (arb): g-e pi on ``qubit_ch`` at ``qubit_freq_ge`` with fixed ``pi_amp``.
      - ``stark_ramp`` (gauss) --> ``stark_tone`` (flat_top): Stark pulse on ``qubit_ampl_ch`` at
        ``qubit_freq_ge + detuning`` with gain ``stark_gain`` and length ``stark_length``.

    Sweep / loop:
      - One loop named ``"gain_loop"`` with ``gain_steps`` iterations.
      - No sweep variable is bound in firmware; the loop simply repeats the sequence.

    Program flow per iteration:
      1. Play ``qubit_pulse`` on ``qubit_ch`` (g-e pi).
      2. ``delay_auto`` until completion (tag ``'wait pi'``).
      3. Play ``stark_tone`` on ``qubit_ampl_ch`` (flat-top Stark pulse).
      4. ``delay_auto`` until completion (tag ``'wait stark'``).
      5. ``delay`` for ``readout_pulse_delay`` to allow the resonator to return to vacuum.
      6. Play ``readout_pulse`` on ``res_ch``.
      7. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources and register Stark/readout/qubit pulses.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ge``, ``res_gain_ge``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ge`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``readout_pulse`` of length ``res_length`` masked by ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``ramp`` (Gaussian) --> ``qubit_pulse`` (arb) at ``qubit_freq_ge`` with phase ``qubit_phase`` and gain ``pi_amp``.
          - Create the loop ``"gain_loop"`` with ``gain_steps`` iterations (no sweep variable bound).
          - Declare the Stark generator on ``qubit_ampl_ch`` and create:
            * ``stark_ramp`` (Gaussian) and ``stark_tone`` (flat_top) with
              carrier ``qubit_freq_ge + detuning``, phase ``qubit_phase``,
              gain ``stark_gain``, and length ``stark_length``.
        """
        ro_ch = cfg['ro_ch']
        res_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']
        stark_ch = cfg['qubit_ampl_ch']

        self.declare_gen(ch=res_ch, nqz=cfg['nqz_res'], ro_ch=ro_ch[0],
                         mux_freqs=cfg['res_freq_ge'],
                         mux_gains=cfg['res_gain_ge'],
                         mux_phases=cfg['res_phase'],
                         mixer_freq=cfg['mixer_freq'])
        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ge'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=res_ch)

        self.add_pulse(ch=res_ch, name="readout_pulse",
                               style="const",
                               length=cfg['res_length'],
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


        self.add_loop("gain_loop", cfg["gain_steps"])
        self.declare_gen(ch=stark_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])
        self.add_gauss(ch=stark_ch, name="stark_ramp", sigma=cfg['stark_sigma'], length = cfg['stark_sigma'] *2)
        self.add_pulse(ch=stark_ch, name="stark_tone",
                       style="flat_top",
                       envelope="stark_ramp",
                       freq=cfg['qubit_freq_ge'] + cfg['detuning'],
                       phase=cfg['qubit_phase'],
                       gain = cfg['stark_gain'],
                       length=cfg['stark_length'],
                       )

    def _body(self, cfg):
        """
        Play one Stark-shift spectroscopy iteration and trigger readout.

        Sequence:
          1) ``qubit_pulse`` on ``qubit_ch`` (g-e pi)
          2) ``delay_auto`` until completion (tag ``'wait pi'``)
          3) ``stark_tone`` on ``qubit_ampl_ch`` (flat-top Stark pulse)
          4) ``delay_auto`` until completion (tag ``'wait stark'``)
          5) ``delay`` for ``readout_pulse_delay`` (no tag)
          6) ``readout_pulse`` on ``res_ch`` (probe)
          7) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=cfg['qubit_ch'], name="qubit_pulse", t=0)  # play qubit pi pulse
        self.delay_auto(t=0.0, tag='wait pi')  # wait for qubit pi pulse to finish
        self.pulse(ch=self.cfg['qubit_ampl_ch'], name="stark_tone", t=0)  # play stark tone
        self.delay_auto(t=0.0, tag='wait stark')  # wait for stark tone to finish
        self.delay(t=cfg['readout_pulse_delay']) #wait for resonator to return to vacuum
        self.pulse(ch=cfg['res_ch'], name="readout_pulse", t=0)  # play readout pulse
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])  # get readout
