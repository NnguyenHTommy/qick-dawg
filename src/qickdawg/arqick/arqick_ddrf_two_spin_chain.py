'''
Chain of XY8 gates for two (or more) 13C spins: every gate has its own tau and its own number of pi pulses (DDRF).

    [b0] gate 0 [b1] gate 1 [b2] ... gate n-1 [bn]

cfg.chain_gate_tau_tdds   : tau of every gate (tdds)
cfg.chain_gate_n_cpmg     : pi pulses of every gate
cfg.chain_gap_tdds        : extra idle time in front of every boundary, n + 1 entries (0, optical re-pump, wait)
cfg.chain_boundary_pulses : n + 1 entries: None (no electron pulse), ("half", MW phase deg) or ("pi", MW phase deg),
                            centered on the boundary; the first and the last must be "half";
                            or ("train", [(delay, MW phase deg), ...], rest): electron pi pulses between two gates, for example to
                            put the electron in ms=-1 for a direct RF pulse.  delay (tdds) counts from the boundary to the center of
                            the first pi, then from center to center; the next gate starts rest (tdds) after the last center.
                            A fourth entry, a MW phase in deg, adds an electron pi/2 at the start of the next gate
A boundary lies one tau of the gate before it after that gate's last pi pulse, and one tau of the next gate before that
gate's first pi pulse.  BellParityDDRF and SwapSweepDDRF have one common tau, so without an electron pulse they keep 2 tau
between two gates.  Here that spacing is tau(before) + tau(after).
The RF of every gate (its own frequency, amplitude and phase) is in the AWG waveform, which the host builds.
Runs on hardware since 61445 (2026-12-28).  The "train" entry is a DRAFT (Claude, 2026-12-28), never run on hardware.
'''

from qickdawg.arqick.arqick_ddrf_bell_parity import BellParityDDRF


class TwoSpinChainDDRF(BellParityDDRF):

    has_pi_train = True         # ARTIQ runners that need the "train" entry refuse an older copy of this file
    has_train_half_pi = True    # the same for its fourth entry

    required_cfg = [k for k in BellParityDDRF.required_cfg
                    if k not in ("C13_measurement_delay_tdds", "bell_boundary_phases_deg", "delay_tdds_gate_crxpi2",
                                 "n_cpmg_gate_crxpi2")] + ["chain_gate_tau_tdds", "chain_gate_n_cpmg", "chain_gap_tdds",
                                                           "chain_boundary_pulses"]

    def shift(self, tdds):
        """Move the next pulse by tdds (may be negative as long as the total delay stays positive)."""
        tdds = int(tdds)
        if tdds:
            self.tdds_offset_register.set_to(self.tdds_offset_register, '+' if tdds > 0 else '-', abs(tdds))

    def chain_half_pi(self, phase_deg, tau_before=None):
        """Electron pi/2, centered tau_before after the last pi pulse; None = first pulse of the shot."""
        cfg = self.cfg
        self.set_pulse_registers(ch=cfg.mw_channel, waveform="half_pi_0", freq=cfg.freq_freg, gain=cfg.mw_gain,
                                 phase=self.deg2reg(phase_deg % 360))
        if tau_before is not None:
            self.offset_computations(pi2_after=True, delay_tau_tdds=tau_before)
            self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=cfg.mw_channel)
        self.sync_all()

    def chain_pi(self, phase_deg, tau_before):
        """Electron pi, centered tau_before after the last pi pulse (offset_computations adds 2 tau between pi pulses)."""
        cfg = self.cfg
        self.shift(-tau_before)
        self.offset_computations(pi2_after=False, delay_tau_tdds=tau_before)
        self.phase_register.set_to(self.deg2reg(phase_deg % 360), physical_unit=False)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=cfg.mw_channel)
        self.sync_all()

    def chain_pi_after(self, phase_deg, delay):
        """Electron pi, centered delay (tdds) after the center of the last pi pulse."""
        cfg = self.cfg
        if not self.pi_len_tdds + self.pi_len_unused_tdds <= delay < 2**30:
            raise ValueError("Two electron pi pulses need more than one pulse packet and less than 2**30 tdds between them.")
        self.shift(delay)
        self.offset_computations(pi2_after=False, delay_tau_tdds=0)
        self.phase_register.set_to(self.deg2reg(phase_deg % 360), physical_unit=False)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=cfg.mw_channel)
        self.sync_all()

    def body(self):
        cfg = self.cfg
        taus, ns = list(cfg.chain_gate_tau_tdds), list(cfg.chain_gate_n_cpmg)
        gaps, pulses = list(cfg.chain_gap_tdds), list(cfg.chain_boundary_pulses)
        if not (len(taus) == len(ns) >= 1 and len(gaps) == len(pulses) == len(taus) + 1):
            raise ValueError("The chain needs one tau and one n_cpmg per gate and one gap and one pulse entry per boundary.")
        if gaps[0] or any(p is None or p[0] != "half" for p in (pulses[0], pulses[-1])):
            raise ValueError("The chain starts and ends with an electron pi/2 and has no gap before the first one.")
        self.pmod_trigger_sequence()
        self.tdds_offset_register.reset()

        for i, (tau, n) in enumerate(zip(taus, ns)):
            before, pulse = (taus[i - 1] if i else None), pulses[i]
            self.shift(gaps[i])
            if pulse is None:
                self.shift(before - tau)                # pi to pi over the boundary: tau(before) + tau(after)
            elif pulse[0] == "half":
                self.chain_half_pi(pulse[1], before)
            elif pulse[0] == "pi":
                self.chain_pi(pulse[1], before)
                self.shift(-tau)                        # pi to pi: one tau after the boundary
            elif pulse[0] == "train":
                last = before                           # the last pi pulse of the gate before is one tau away from the boundary
                for delay, phase in pulse[1]:
                    self.chain_pi_after(phase, last + int(delay))
                    last = 0
                if len(pulse) > 3 and pulse[3] is not None:
                    self.chain_half_pi(pulse[3], last + int(pulse[2]))
                else:
                    self.shift(last + int(pulse[2]) - tau)  # first pi of the next gate: rest + tau after the last center
            else:
                raise ValueError("A boundary pulse is None, ('half', phase), ('pi', phase) or ('train', pulses, rest).")
            half = pulse is not None and (pulse[0] == "half" or (pulse[0] == "train" and len(pulse) > 3 and pulse[3] is not None))
            self.cpmg_xy8_gate(gate_index=i, pi_2_pulse_before=half,
                               delay_tau_tdds=tau, n_cpmg_pulses=n)
        self.shift(gaps[-1])
        self.chain_half_pi(pulses[-1][1], taus[-1])
        self.sync_all(cfg.pulse_seq_delay_treg)
