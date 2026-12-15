"""Bare nuclear memory during reset attempts, with one nuclear DDRF pi echo at the midpoint.

The attempt train is split into two equal halves around a calibrated DDRF
CRX(+/-pi) gate (electron in ms=0 after the A1 resets, so the nucleus sees X(pi)):

    prep -> [q + (N/2) attempts] -> DDRF pi gate -> [q + (N/2) attempts] -> readout

Both free intervals are identical, measured between gate boundaries, so
quasi-static detuning and the mean attempt-induced phase are refocused.
attempt_count is the TOTAL number of attempts and must be even.
"""

from numbers import Integral

from qickdawg.arqick.DDRF.arqick_ddrf_reset_memory import ResetMemoryDDRF


class ResetMemoryEchoDDRF(ResetMemoryDDRF):
    required_cfg = ResetMemoryDDRF.required_cfg + ["n_cpmg_gate_crxpi"]

    def initialize(self):
        cfg = self.cfg
        n_pi = cfg.n_cpmg_gate_crxpi
        if isinstance(n_pi, bool) or not isinstance(n_pi, Integral) or not 1 <= n_pi < 2**30:
            raise ValueError("n_cpmg_gate_crxpi must be a positive integer below 2**30.")
        count = cfg.attempt_count
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0 or count % 2:
            raise ValueError("attempt_count must be a nonnegative even integer (N/2 on each side of the echo).")
        if cfg.z_projection:
            raise ValueError("The echo variant supports X and Y readout only.")
        super().initialize()

    def attempt_block(self, count, suffix, gate_index):
        """One block of `count` attempts; same pulse arithmetic as ResetMemoryDDRF.storage()."""
        if not count:
            return
        cfg, timing = self.cfg, self.timing
        tau = cfg.delay_tdds_gate_crxpi2
        offset = self.tdds_offset_register
        offset.set_to(offset, "+", timing.q)
        self.attempt_counter.set_to(count - 1)
        self.label("RESET_ATTEMPT_" + suffix)
        self.set_pulse_registers(
            ch=cfg.mw_channel,
            waveform="half_pi_0",
            freq=cfg.freq_freg,
            gain=cfg.mw_gain,
            phase=self.deg2reg(0),
        )
        self.offset_computations(pi2_after=True, delay_tau_tdds=tau)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=cfg.mw_channel)
        self.sync_all()
        self.cpmg_xy8_gate(
            gate_index=gate_index, pi_2_pulse_before=True, delay_tau_tdds=timing.spacing, n_cpmg_pulses=1
        )
        # Move the virtual gate boundary past this A1 pulse and its guard.
        offset.set_to(offset, "+", timing.period - timing.spacing - tau)
        self.loopnz(self.attempt_counter.page, self.attempt_counter.addr, "RESET_ATTEMPT_" + suffix)

    def storage(self):
        cfg = self.cfg
        half = cfg.attempt_count // 2
        self.attempt_block(half, "A", gate_index=4)
        # Nuclear echo: the RF waveform supplies the DDRF pi; these MW pulses are
        # its XY8 train. Its start boundary is the slot after the last reset guard.
        self.cpmg_xy8_gate(
            gate_index=6,
            pi_2_pulse_before=False,
            delay_tau_tdds=cfg.delay_tdds_gate_crxpi2,
            n_cpmg_pulses=cfg.n_cpmg_gate_crxpi,
        )
        self.attempt_block(half, "B", gate_index=7)
