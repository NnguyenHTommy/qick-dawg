'''
Nuclear Z calibration after the reduced SWAP initialization (DDRF).
RamseyNuclearXSwapDDRF with the first Ramsey CROTX(pi/2) (gate 2) replaced by the reset-memory Z projection
(gate 5: electron CPMG during an unconditional RF pi/2 on the AWG, nuclear Z -> -Y) and no storage delay.
DRAFT (Claude, 2026-12-15) - never run.
Electron phase correction (Claude, 2026-12-15): cfg.e_phase_corr_pdegrees (default 0) is added to the phase of the
electron pi/2 that follows each CROTX while the electron is in superposition (init and readout map). It absorbs the
deterministic electron phase a DDRF gate leaves. The XY8 pi-pulse phases inside the gates are not changed.
'''

from qickdawg.arqick.DDRF.arqick_ddrf_reset_memory import ResetMemoryDDRF


class ZCalNuclearSwapDDRF(ResetMemoryDDRF):

    def body(self):
        cfg = self.cfg
        e_corr = float(getattr(cfg, "e_phase_corr_pdegrees", 0.0)) % 360  # electron pi/2 after each CROTX
        if cfg.attempt_count or not cfg.z_projection:
            raise ValueError("Z calibration needs attempt_count = 0 and z_projection = True.")
        self.pmod_trigger_sequence()
        self.tdds_offset_register.reset()

        # NUCLEAR SPIN INITIALIZATION (as RamseyNuclearXSwapDDRF)
        # e RY(pi/2)
        self.set_pulse_registers(ch=cfg.mw_channel, waveform="half_pi_0", freq=cfg.freq_freg, gain=cfg.mw_gain, phase=self.deg2reg(90))
        self.pulse(ch=cfg.mw_channel)
        self.sync_all()

        # e-n CROTX(pi/2)
        self.cpmg_xy8_gate(gate_index=0, pi_2_pulse_before=True, delay_tau_tdds=cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=cfg.n_cpmg_gate_crxpi2)

        # e RX(pi/2), phase corrected for the electron phase left by the CROTX
        self.set_pulse_registers(ch=cfg.mw_channel, waveform="half_pi_0", freq=cfg.freq_freg, gain=cfg.mw_gain, phase=self.deg2reg(e_corr))
        self.offset_computations(pi2_after=True, delay_tau_tdds=cfg.delay_tdds_gate_crxpi2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=cfg.mw_channel)
        self.sync_all()

        # e-n CROTY(-+pi/2)
        self.cpmg_xy8_gate(gate_index=1, pi_2_pulse_before=True, delay_tau_tdds=cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=cfg.n_cpmg_gate_crxpi2)

        # wait for optical pump (electron re-initialized to ms=0)
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', cfg.C13_measurement_delay_tdds)

        # Z projection: electron CPMG while the AWG plays an unconditional RF pi/2 (nuclear Z -> -Y)
        self.cpmg_xy8_gate(gate_index=5, pi_2_pulse_before=False, delay_tau_tdds=cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=cfg.n_cpmg_gate_crxpi2)

        # READOUT MAP (as RamseyNuclearXSwapDDRF)
        # e RY(pi/2)
        self.set_pulse_registers(ch=cfg.mw_channel, waveform="half_pi_0", freq=cfg.freq_freg, gain=cfg.mw_gain, phase=self.deg2reg(90))
        self.offset_computations(pi2_after=True, delay_tau_tdds=cfg.delay_tdds_gate_crxpi2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=cfg.mw_channel)
        self.sync_all()

        # e-n CROTX(pi/2)
        self.cpmg_xy8_gate(gate_index=3, pi_2_pulse_before=True, delay_tau_tdds=cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=cfg.n_cpmg_gate_crxpi2)

        # e RX(pi/2), phase corrected for the electron phase left by the CROTX
        self.set_pulse_registers(ch=cfg.mw_channel, waveform="half_pi_0", freq=cfg.freq_freg, gain=cfg.mw_gain, phase=self.deg2reg(e_corr))
        self.offset_computations(pi2_after=True, delay_tau_tdds=cfg.delay_tdds_gate_crxpi2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=cfg.mw_channel)
        self.sync_all(cfg.pulse_seq_delay_treg)
