"""Bare nuclear memory during repeated [MW pi - A1 reset] attempts (reset-induced dephasing).

Same integer pulse ledger as ResetMemoryDDRF. An attempt there is: half pulse - spacing - pi - A1. Here the two MW
pulses of an attempt have their own gains, so the half pulse can be muted without moving any other edge:

    attempt_first_gain = 0,       attempt_pi_gain = mw_gain   pi - A1 (default of the host)
    attempt_first_gain = mw_gain, attempt_pi_gain = mw_gain   pi/2 - pi - A1 (identical to ResetMemoryDDRF)
    attempt_first_gain = 0,       attempt_pi_gain = 0         A1 only (laser control)

A muted pulse is still played with gain 0, so the timing of all variants is the same.
"""

from qickdawg.arqick.DDRF.arqick_ddrf_reset_memory import ResetMemoryDDRF


class ResetMemoryPiDDRF(ResetMemoryDDRF):
    required_cfg = ResetMemoryDDRF.required_cfg + ["attempt_first_gain", "attempt_pi_gain"]

    def storage(self):
        cfg, timing = self.cfg, self.timing
        if cfg.z_projection:
            raise ValueError("The pi - A1 variant supports X and Y readout only.")
        if not cfg.attempt_count:
            return
        tau = cfg.delay_tdds_gate_crxpi2
        offset = self.tdds_offset_register
        offset.set_to(offset, "+", timing.q)
        self.attempt_counter.set_to(cfg.attempt_count - 1)
        self.label("RESET_ATTEMPT")
        self.set_pulse_registers(
            ch=cfg.mw_channel,
            waveform="half_pi_0",
            freq=cfg.freq_freg,
            gain=cfg.attempt_first_gain,
            phase=self.deg2reg(0),
        )
        self.offset_computations(pi2_after=True, delay_tau_tdds=tau)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=cfg.mw_channel)
        self.sync_all()
        # cpmg_xy8_gate takes its gain from cfg.mw_gain at assembly time.
        gain = cfg.mw_gain
        cfg.mw_gain = cfg.attempt_pi_gain
        try:
            self.cpmg_xy8_gate(
                gate_index=4, pi_2_pulse_before=True, delay_tau_tdds=timing.spacing, n_cpmg_pulses=1
            )
        finally:
            cfg.mw_gain = gain
        # Move the virtual gate boundary past this A1 pulse and its guard.
        offset.set_to(offset, "+", timing.period - timing.spacing - tau)
        self.loopnz(self.attempt_counter.page, self.attempt_counter.addr, "RESET_ATTEMPT")
