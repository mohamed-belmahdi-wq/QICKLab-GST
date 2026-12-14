"""
SingleShotProgramF.py

This helps calibrate the single-shot readout so it can detect when the qubit is in the f state. It is used when working with higher-level states.

Dependencies:
    - qick

Usage:
    Import the module and use the functions such as SingleShotProgramF as needed.

Theme of this file:
This file should strictly contain low-level pulse sequences. If you want to write high-level experimental logic, please go to the src/qicklab/experiments folder. If you want to do data analysis, please go to the src/qicklab/analysis folder.
"""

from qick.asm_v2 import AveragerProgramV2, QickSweep1D

class SingleShotProgramF(AveragerProgramV2):
    """
    Run a single-shot measurement sequence for the f state: prepare ``|f>``
    using sequential g-e and e-f pi pulses, then read out. The program
    configures the readout MUX (e-f manifold), builds the qubit/readout pulses,
    and defines a simple repetition loop (no parameter sweep) to collect
    multiple shots.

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
      - ``sigma`` (int): Width for the g-e Gaussian envelope.
      - ``qubit_freq_ge`` (float): Drive frequency for the g-e pi pulse.
      - ``qubit_phase`` (float): Phase used for qubit pulses.
      - ``pi_amp`` (int/float): Gain for the g-e pi pulse.
      - ``sigma_ef`` (int): Width for the e-f Gaussian envelope.
      - ``qubit_freq_ef`` (float): Drive frequency for the e-f pi pulse.
      - ``pi_ef_amp`` (int/float): Gain for the e-f pi pulse.
      - ``steps`` (int): Number of loop iterations (shots) in ``shotloop``.
      - ``trig_time`` (int): Time from the start of the readout pulse at which to assert the acquisition trigger.

    Pulses and envelopes created:
      - ``res_pulse`` (const): Readout pulse on ``res_ch``; masked by ``list_of_all_qubits``.
      - ``geramp`` (gauss) --> ``ge_pi_pulse`` (arb): g-e pi on ``qubit_ch`` at ``qubit_freq_ge`` with fixed ``pi_amp``.
      - ``eframp`` (gauss) --> ``ef_pi_pulse`` (arb): e-f pi on ``qubit_ch`` at ``qubit_freq_ef`` with fixed ``pi_ef_amp``.

    Sweep / loop:
      - One loop named ``"shotloop"`` with ``steps`` iterations.
      - No swept bindings; the loop repeats the same sequence to acquire single-shot data.

    Program flow per loop iteration:
      1. Play ``ge_pi_pulse`` on ``qubit_ch`` (g-e pi).
      2. ``delay_auto`` with 0.0 (no tag).
      3. Play ``ef_pi_pulse`` on ``qubit_ch`` (e-f pi).
      4. ``delay_auto`` with 0.0 (no tag).
      5. Play the readout ``res_pulse`` on ``res_ch``.
      6. Trigger data acquisition with ``trigger(ros=ro_ch, pins=[0], t=trig_time)``.

    Returns:
      - ``None``. I/Q data are captured by the QICK readout engines and returned
        by the higher-level experiment/driver.
    """
    def _initialize(self, cfg):
        """
        Build hardware resources, pulses, and the shot repetition loop.

        Actions:
          - Declare the readout MUX generator on ``res_ch`` with per-qubit MUX
            frequencies/gains/phases (``res_freq_ef``, ``res_gain_ef``, ``res_phase``) and ``mixer_freq``.
          - Declare readout channels in ``ro_ch`` with lengths ``res_length`` and demod phases ``ro_phase``
            at demod freqs ``res_freq_ef`` (``gen_ch=res_ch``).
          - Register a constant readout pulse ``res_pulse`` of length ``res_length``, masked by ``list_of_all_qubits``.
          - Declare the qubit generator on ``qubit_ch`` and create:
            * ``geramp`` (Gaussian) --> ``ge_pi_pulse`` at ``qubit_freq_ge`` with phase ``qubit_phase`` and gain ``pi_amp``.
            * ``eframp`` (Gaussian) --> ``ef_pi_pulse`` at ``qubit_freq_ef`` with phase ``qubit_phase`` and gain ``pi_ef_amp``.
          - Create the loop ``"shotloop"`` with ``steps`` iterations (no sweep variables).
        """
        ro_chs = cfg['ro_ch']
        gen_ch = cfg['res_ch']
        qubit_ch = cfg['qubit_ch']

        self.declare_gen(ch=gen_ch, nqz=cfg['nqz_res'], ro_ch=ro_chs[0],
                         mux_freqs=cfg['res_freq_ef'],
                         mux_gains=cfg['res_gain_ef'],
                         mux_phases=cfg['res_phase'],
                         mixer_freq=cfg['mixer_freq'])

        for ch, f, ph in zip(cfg['ro_ch'], cfg['res_freq_ef'], cfg['ro_phase']):
            self.declare_readout(ch=ch, length=cfg['res_length'], freq=f, phase=ph, gen_ch=gen_ch)

        self.add_pulse(ch=gen_ch, name="res_pulse",
                       style="const",
                       length=cfg["res_length"],
                       mask=cfg["list_of_all_qubits"]  # [0, 1, 2, 3, 4, 5],
                       )

        self.declare_gen(ch=qubit_ch, nqz=cfg['nqz_qubit'], mixer_freq=cfg['qubit_mixer_freq'])

        self.add_gauss(ch=qubit_ch, name="geramp", sigma=cfg['sigma'], length=cfg['sigma'] * 4, even_length=False)

        self.add_pulse(ch=qubit_ch, name="ge_pi_pulse",
                       style="arb",
                       envelope="geramp",
                       freq=cfg['qubit_freq_ge'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_amp'],
                       )
        self.add_gauss(ch=qubit_ch, name="eframp", sigma=cfg['sigma_ef'], length=cfg['sigma_ef'] * 4, even_length=False)

        self.add_pulse(ch=qubit_ch, name="ef_pi_pulse",
                       style="arb",
                       envelope="eframp",
                       freq=cfg['qubit_freq_ef'],
                       phase=cfg['qubit_phase'],
                       gain=cfg['pi_ef_amp'],
                       )
        # >TODO< figure out where this loop is and add it here
        self.add_loop("shotloop", cfg["steps"])  # number of total shots

    def _body(self, cfg):
        """
        Play one single-shot iteration (prepare f) and trigger readout.

        Sequence:
          1) ``ge_pi_pulse`` on ``qubit_ch`` (g-e pi)
          2) ``delay_auto`` with 0.0 (no tag)
          3) ``ef_pi_pulse`` on ``qubit_ch`` (e-f pi; prepares ``|f>``)
          4) ``delay_auto`` with 0.0 (no tag)
          5) ``res_pulse`` on ``res_ch`` (probe)
          6) ``trigger`` to acquire on all ``ro_ch`` with onset ``trig_time``
        """
        self.pulse(ch=self.cfg["qubit_ch"], name="ge_pi_pulse", t=0)  # play pulse
        self.delay_auto(0.0)
        self.pulse(ch=self.cfg["qubit_ch"], name="ef_pi_pulse", t=0)  # play pulse
        self.delay_auto(0.0)
        self.pulse(ch=cfg['res_ch'], name="res_pulse", t=0)  # play probe pulse
        self.trigger(ros=cfg['ro_ch'], pins=[0], t=cfg['trig_time'])
