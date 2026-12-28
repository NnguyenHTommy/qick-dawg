'''
SWAP sweep: k reduced SWAPs between the electron and one 13C spin in a row, without any laser in between (DDRF).

A chain of identical XY8 gates (RF on the AWG) with an optional electron pi/2 on every gate boundary:

    [p0] gate [p1] gate [p2] ... gate [p_end]          one tau from every boundary to the nearest pi pulse

cfg.swap_boundary_phases_deg : one entry per boundary (number of gates + 1).  None = no electron pulse there,
                               a number = electron pi/2 with that MW phase in degrees (0 = RX, 90 = RY).
Same pulses and spacings as BellParityDDRF, but the chain starts right after the first A1 pump: there is no
initialization SWAP and no re-pump.  The host picks the phases and the AWG waveform (arqick_artiq_ddrf_transfer_sweep.py).
DRAFT (Claude, 2026-12-28) - never run on hardware.
'''

from qickdawg.arqick.arqick_ddrf_bell_parity import BellParityDDRF


class SwapSweepDDRF(BellParityDDRF):

    required_cfg = [k for k in BellParityDDRF.required_cfg
                    if k not in ("C13_measurement_delay_tdds", "bell_boundary_phases_deg")] + ["swap_boundary_phases_deg"]

    def body(self):
        phases = list(self.cfg.swap_boundary_phases_deg)
        if len(phases) < 2 or phases[0] is None or phases[-1] is None:
            raise ValueError("swap_boundary_phases_deg needs one entry per boundary, with a first and a final electron pi/2.")
        self.pmod_trigger_sequence()
        self.tdds_offset_register.reset()

        self.half_pi(phases[0], after_gate=False)
        self.sync_all()
        self.gate(0, True)
        for i, phase in enumerate(phases[1:-1], start=1):
            if phase is not None:
                self.half_pi(phase)
                self.sync_all()
            self.gate(i, phase is not None)
        self.half_pi(phases[-1])
        self.sync_all(self.cfg.pulse_seq_delay_treg)
