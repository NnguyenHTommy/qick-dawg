"""Nuclear Ramsey with a Z readout after the reduced SWAP (DDRF).

Same body as RamseyNuclearXSwapDDRF (reduced SWAP, A1 re-pump, Ramsey CROTX(pi/2) with the electron in ms=0,
free precession delay_tdds, readout map e RY(pi/2) - CROT - e RX(pi/2)). After the free precession it adds the
reset-memory Z projection: an electron XY8 gate (gate_index 5) without pi/2 pulses around it, during which the AWG
plays an unconditional RF pi/2 that rotates nuclear Z to -Y. The electron is in ms=0 for the whole gate (N even).

Timing: the projection gate follows the previous gate boundary exactly as in ResetMemoryDDRF with zero attempts
(first pi 2*tau after the last pi of the Ramsey gate plus delay_tdds), so the readout map starts one gate
(2 * N * tau) later than in the X / Y programs. The ARTIQ runner must add that gate to its readout delay.
"""

from qickdawg.arqick.DDRF.arqick_ddrf_ramsey_nuclear_X_swap import RamseyNuclearXSwapDDRF


class RamseyNuclearZSwapDDRF(RamseyNuclearXSwapDDRF):
    def storage(self):
        super().storage()  # free precession: offset += delay_tdds
        # Z projection: electron XY8 only; the unconditional RF pi/2 comes from the AWG waveform.
        self.cpmg_xy8_gate(
            gate_index=5,
            pi_2_pulse_before=False,
            delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2,
            n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2,
        )
