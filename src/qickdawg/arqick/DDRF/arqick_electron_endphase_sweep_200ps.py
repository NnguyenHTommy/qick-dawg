'''
Electron end-phase sweep with N = 0 allowed (no RF, MW only)
=======================================================================
Same pulses, phases and timing bookkeeping as CPMGXY8EndPhaseSweepFineRes
(arqick_cpmgxy8_endphase_sweep_200ps.py):

    pi/2 (phase 90) - [tau - (pi - 2tau -)^(N-1) pi - tau] - pi/2 (phase 0 + swept end phase)

with one addition: n_cpmg = 0 gives an electron Ramsey at fixed spacing

    pi/2 (phase 90) - ramsey_delay_tdds (centre to centre) - pi/2 (phase 0 + swept end phase)

The N = 0 fringe phase is the phase difference between the two pi/2 pulses (plus the detuning x the short
spacing).  Comparing it with the N > 0 fringe phase splits an electron phase offset into a part from the pi/2
pulses (constant in N) and a part from the pi pulses (linear in N).

The parent's XY8 loop cannot run with n_cpmg = 0 (its loop counter starts at n_cpmg - 1), so N = 0 takes a
separate branch.  N >= 1 runs the parent's body unchanged.
'''

from qickdawg.arqick.DDRF.arqick_cpmgxy8_endphase_sweep_200ps import CPMGXY8EndPhaseSweepFineRes


class ElectronEndPhaseSweepFineRes(CPMGXY8EndPhaseSweepFineRes):
    '''CPMG XY8 end-phase sweep that also allows n_cpmg = 0 (pi/2 - delay - pi/2, end phase swept).'''

    def body(self):
        if int(self.cfg.n_cpmg) >= 1:
            super().body()
            return
        if int(self.cfg.ramsey_delay_tdds) < self.cfg.mw_pi2_tdds + self.half_pi_len_unused_tdds:
            raise ValueError(
                f"ramsey_delay_tdds ({self.cfg.ramsey_delay_tdds}) must be at least mw_pi2_tdds + "
                f"{self.half_pi_len_unused_tdds} (pi/2 waveform length) so the two pi/2 pulses do not overlap.")

        self.pmod_trigger_sequence()

        self.tdds_offset_register.reset()
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(90))
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # After sync_all the time reference is the end of the first pi/2 waveform (pi/2 + its unused tail).
        # The second pi/2 must start ramsey_delay_tdds after the first one started (equal widths, so the
        # centre-to-centre spacing is ramsey_delay_tdds).  offset_computations(pi2_after=True, delay) adds
        # delay - pi_to_pi2_correction - pi_len_unused, so pre-load the difference here.
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+',
                                         self.pi_len_unused_tdds - self.half_pi_len_unused_tdds - self.cfg.mw_pi2_tdds)
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', self.pi_to_pi2_correction_tdds)

        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(0))
        self.offset_computations(pi2_after=True, delay_tau_tdds=int(self.cfg.ramsey_delay_tdds))
        self.phase_register.set_to(self.end_phase_register, physical_unit=False)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all(self.cfg.pulse_seq_delay_treg)
