"""Bare nuclear Ramsey memory during repeated electron MW / A1 reset attempts."""

from numbers import Integral
from typing import NamedTuple

from qickdawg.arqick.DDRF.arqick_ddrf_ramsey_nuclear_X_swap import RamseyNuclearXSwapDDRF


class AttemptTiming(NamedTuple):
    """Integer TDDS times relative to the rising edge of an attempt's MW half pulse."""

    q: int  # MW half-pulse width
    spacing: int  # nominal MW center spacing (odd q puts pi half a sample early)
    pi_to_a1: int  # actual pi center to modeled A1 optical onset
    reset_width: int  # physical A1 duration
    post_reset: int  # optical end to next half-pulse rising edge

    @property
    def pi_center(self):
        return self.q // 2 + self.spacing

    @property
    def a1_onset(self):
        return self.pi_center + self.pi_to_a1

    @property
    def period(self):
        return self.a1_onset + self.reset_width + self.post_reset

    def storage(self, count):
        # Shift the first half-pulse center one q past the end of preparation.
        # At zero attempts the original Ramsey preparation / mapping boundary is used.
        return self.q + count * self.period if count else 0

    def validate(self, count, tau, gate_count, repump, reps):
        for value in (*self, count, tau, gate_count, repump, reps):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError("MW, gate, reset and repetition settings must be integer counts.")
        if min(self.q, self.reset_width, tau, gate_count, reps) <= 0 or min(count, self.post_reset, repump) < 0:
            raise ValueError("Invalid pulse duration, gate count, reset buffer or shot/attempt count.")
        half_packet = 16 * max((self.q + 30) // 16, 3)
        pi_packet = 16 * max((2 * self.q + 30) // 16, 3)
        if tau < max(half_packet + (self.q + 1) // 2, pi_packet - self.q // 2):
            raise ValueError("DDRF tau is too short for the padded MW packets.")
        if self.spacing < half_packet + (self.q + 1) // 2 or self.pi_to_a1 < self.q:
            raise ValueError("MW packets overlap or the A1 onset precedes the MW pi falling edge.")
        if self.q + self.pi_to_a1 + self.reset_width + self.post_reset < pi_packet:
            raise ValueError("Attempt period is too short for the pi packet tail.")
        if (
            max(2 * tau + repump + 16, 2 * self.spacing + 16, self.period + 16, gate_count, count, reps)
            >= 2**30
        ):
            raise ValueError("Attempt settings exceed the tProc v1 signed immediate range.")


class ResetMemoryDDRF(RamseyNuclearXSwapDDRF):
    required_cfg = [k for k in RamseyNuclearXSwapDDRF.required_cfg if k != "delay_tdds"] + [
        "attempt_count",
        "attempt_spacing_tdds",
        "pi_to_a1_tdds",
        "reset_width_tdds",
        "post_reset_tdds",
        "z_projection",
    ]

    def initialize(self):
        cfg = self.cfg
        self.timing = AttemptTiming(
            cfg.mw_pi2_tdds,
            cfg.attempt_spacing_tdds,
            cfg.pi_to_a1_tdds,
            cfg.reset_width_tdds,
            cfg.post_reset_tdds,
        )
        self.timing.validate(
            cfg.attempt_count,
            cfg.delay_tdds_gate_crxpi2,
            cfg.n_cpmg_gate_crxpi2,
            cfg.C13_measurement_delay_tdds,
            cfg.reps,
        )
        gen = self.soccfg["gens"][cfg.mw_channel]
        if (
            gen["samps_per_clk"] != 16
            or gen["f_fabric"] != 307.2
            or self.soccfg["tprocs"][0]["f_time"] != 307.2
        ):
            raise ValueError("DDRF memory requires the 307.2 MHz clocks and 16 MW samples per tick.")
        q = self.timing.q
        half_words = max((q + 30) // 16, 3)
        pi_words = max((2 * q + 30) // 16, 3)
        if pi_words >= 2**16 or 256 * (half_words + pi_words) > gen["maxlen"]:
            raise ValueError("Padded MW waveform bank exceeds generator memory.")
        super().initialize()
        if cfg.attempt_count:
            self.attempt_counter = self.new_gen_reg(cfg.mw_channel, name="attempt_counter")

    def storage(self):
        cfg, timing = self.cfg, self.timing
        tau = cfg.delay_tdds_gate_crxpi2
        offset = self.tdds_offset_register
        if cfg.attempt_count:
            offset.set_to(offset, "+", timing.q)
            self.attempt_counter.set_to(cfg.attempt_count - 1)
            self.label("RESET_ATTEMPT")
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
            # A single XY8 entry starts at X. Its normal packet-tail arithmetic
            # places the electron pi relative to the preceding half pulse.
            self.cpmg_xy8_gate(
                gate_index=4, pi_2_pulse_before=True, delay_tau_tdds=timing.spacing, n_cpmg_pulses=1
            )
            # The next Ramsey helper expects the last pi a tau before its gate
            # boundary. Move that virtual boundary past this A1 pulse and guard.
            offset.set_to(offset, "+", timing.period - timing.spacing - tau)
            self.loopnz(self.attempt_counter.page, self.attempt_counter.addr, "RESET_ATTEMPT")

        if cfg.z_projection:
            # The accompanying unconditional RF gate rotates nuclear Z to -Y.
            self.cpmg_xy8_gate(
                gate_index=5, pi_2_pulse_before=False, delay_tau_tdds=tau, n_cpmg_pulses=cfg.n_cpmg_gate_crxpi2
            )
