'''
Electron-13C Bell state after the reduced SWAP, read out by parity mapping (DDRF).

Same initialization as RamseyNuclearXSwapDDRF.  After the A1 re-pump the shot is a chain of identical-length XY8
gates (RF on the AWG) with an optional electron pi/2 on every gate boundary:

    [p0] gate [p1] gate [p2] ... gate [p_end]          one tau from every boundary to the nearest pi pulse

cfg.bell_boundary_phases_deg : one entry per boundary (number of gates + 1).  None = no electron pulse there,
                               a number = electron pi/2 with that MW phase in degrees (0 = RX, 90 = RY).
p0 = 90 with the first gate a CROTX(pi/2) makes the Bell state.  There is NO laser and no electron reset between the
Bell state and the final readout.  The host picks the boundary phases and the AWG waveform for each correlator
(arqick_artiq_ddrf_bell_parity.py).
DRAFT (Claude, 2026-12-22) - never run on hardware.
'''

from qickdawg.arqick.DDRF.arqick_ddrf_ramsey_nuclear_X_swap import RamseyNuclearXSwapDDRF


class BellParityDDRF(RamseyNuclearXSwapDDRF):

    required_cfg = [k for k in RamseyNuclearXSwapDDRF.required_cfg if k != "delay_tdds"] + ["bell_boundary_phases_deg"]

    def half_pi(self, phase_deg, after_gate=True):
        """Electron pi/2; after_gate places its center one tau after the last pi pulse (plus any added offset)."""
        cfg = self.cfg
        self.set_pulse_registers(ch=cfg.mw_channel, waveform="half_pi_0", freq=cfg.freq_freg, gain=cfg.mw_gain,
                                 phase=self.deg2reg(phase_deg % 360))
        if after_gate:
            self.offset_computations(pi2_after=True, delay_tau_tdds=cfg.delay_tdds_gate_crxpi2)
            self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=cfg.mw_channel)

    def gate(self, index, pulse_before):
        cfg = self.cfg
        self.cpmg_xy8_gate(gate_index=index, pi_2_pulse_before=pulse_before,
                           delay_tau_tdds=cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=cfg.n_cpmg_gate_crxpi2)

    def body(self):
        cfg = self.cfg
        phases = list(cfg.bell_boundary_phases_deg)
        if len(phases) < 2 or phases[-1] is None:
            raise ValueError("bell_boundary_phases_deg needs one entry per boundary and a final electron pi/2.")
        e_corr = float(getattr(cfg, "e_phase_corr_pdegrees", 0.0))
        self.pmod_trigger_sequence()
        self.tdds_offset_register.reset()

        # NUCLEAR SPIN INITIALIZATION (as RamseyNuclearXSwapDDRF): RY, CROTX, RX(+e_corr), CROTY
        self.half_pi(90, after_gate=False)
        self.sync_all()
        self.gate(0, True)
        self.half_pi(e_corr)
        self.sync_all()
        self.gate(1, True)

        # wait for the optical pump (electron back to ms=0)
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', cfg.C13_measurement_delay_tdds)

        # BELL PREPARATION AND PARITY READOUT: no laser from here to the final readout
        for i, phase in enumerate(phases[:-1]):
            if phase is not None:
                self.half_pi(phase)
                self.sync_all()
            self.gate(2 + i, phase is not None)
        self.half_pi(phases[-1])
        self.sync_all(cfg.pulse_seq_delay_treg)
