"""
SingleQubitGSTProgram.py

Low-level QICK program for standard Gate Set Tomography on Quiet.

Purpose:
Define the GST control pulses, execute one configurable GST sequence,
and append the final readout measurement.

Supported operations:
Gxpi2 : X(pi/2)
Gypi2 : Y(pi/2)
()    : explicit idle layer (an entirely empty circuit has no gates)

Dependencies:
qick

Usage:
Imported by SingleQubitGSTMeasurement.py or SingleQubitGSTRender.py.

Theme of this file:
Pulse definition and GST sequence execution only.
"""

from qick.asm_v2 import AveragerProgramV2


class SingleQubitGSTProgram(AveragerProgramV2):


    def _initialize(self, cfg):

        ro_ch = cfg["ro_ch"]
        res_ch = cfg["res_ch"]
        qubit_ch = cfg["qubit_ch"]

        # Configure Quiet's resonator readout generator.
        self.declare_gen(
            ch=res_ch,
            nqz=cfg["nqz_res"],
            ro_ch=ro_ch[0],
            mux_freqs=cfg["res_freq_ge"],
            mux_gains=cfg["res_gain_ge"],
            mux_phases=cfg["res_phase"],
            mixer_freq=cfg["mixer_freq"]
        )

        # Configure the readout channels.
        for ch, freq, phase in zip(
            ro_ch,
            cfg["res_freq_ge"],
            cfg["ro_phase"]
        ):
            self.declare_readout(
                ch=ch,
                length=cfg["res_length"],
                freq=freq,
                phase=phase,
                gen_ch=res_ch
            )

        # Define the resonator readout pulse.
        self.add_pulse(
            ch=res_ch,
            name="res_pulse",
            style="const",
            length=cfg["res_length"],
            mask=cfg["list_of_all_qubits"]
        )

        # Configure the qubit drive generator.
        self.declare_gen(
            ch=qubit_ch,
            nqz=cfg["nqz_qubit"],
            mixer_freq=cfg["qubit_mixer_freq"]
        )

        # Define the Gaussian envelope.
        self.add_gauss(
            ch=qubit_ch,
            name="gauss_env",
            sigma=cfg["sigma"],
            length=cfg["sigma"] * 4,
            even_length=False
        )

        # X(pi/2) Gaussian pulse.
        self.add_pulse(
            ch=qubit_ch,
            name="p_gauss",
            style="arb",
            envelope="gauss_env",
            freq=cfg["qubit_freq_ge"],
            phase=cfg["qubit_phase"],
            gain=cfg["pi_amp"] / 2
        )

        # Y(pi/2) Gaussian pulse.
        self.add_pulse(
            ch=qubit_ch,
            name="p_gauss_90",
            style="arb",
            envelope="gauss_env",
            freq=cfg["qubit_freq_ge"],
            phase=cfg["qubit_phase"] + 90,
            gain=cfg["pi_amp"] / 2
        )

        # GST repeats each distinct circuit in hardware. Rendering omits this loop.
        if "gst_shots" in cfg:
            self.add_loop("shotloop", cfg["gst_shots"])

    def _body(self, cfg):

        # Execute the GST sequence in order.
        for gate in cfg["sequence"]:

            # X(pi/2) rotation.
            if gate.name == "Gxpi2":
                self.pulse(
                    ch=cfg["qubit_ch"],
                    name="p_gauss",
                    t=0
                )
                self.delay_auto(0.0)

            # Y(pi/2) rotation.
            elif gate.name == "Gypi2":
                self.pulse(
                    ch=cfg["qubit_ch"],
                    name="p_gauss_90",
                    t=0
                )
                self.delay_auto(0.0)

            # Idle operation.
            elif len(gate.components) == 0:
                self.delay_auto(cfg["idle_delay"])

            # Unsupported GST operation.
            else:
                raise ValueError(f"Unknown GST operation: {gate}")

        # Play the resonator readout pulse.
        self.pulse(
            ch=cfg["res_ch"],
            name="res_pulse",
            t=0
        )

        # Trigger acquisition.
        self.trigger(
            ros=cfg["ro_ch"],
            pins=[0],
            t=cfg["trig_time"]
        )
