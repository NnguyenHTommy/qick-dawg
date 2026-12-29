"""Direct nuclear RF Rabi with population readout in the ms=-1 manifold.

The host sweeps RF_duration_tdds; RF_guard_tdds is a fixed guard on each side.
Reduced swap/repump prepares nuclear Z. After the direct RF pulse, the host's
unconditional DDRF +X gate maps Z to -Y before conditional CRY(-/+pi/2) analysis
and electron RY(-pi/2) tomography. Use calibrated pi/2 pulse area and N=4k.

cfg.e_phase_corr_pdegrees (default 0, as in the Ramsey, Z-check and Bell programs) is added to the second electron pi/2 of
each pair: the phase that the electron gathers during the conditional gate between the two pulses.
"""

from numbers import Integral

from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram
from qickdawg.arqick.standard_ops import StandardOps

class RabiNuclearZSwapDirectRF(StandardOps, NVAveragerProgram):

    has_e_phase_corr = True     # the ARTIQ runner refuses a correction with an older copy of this file, which would ignore it

    required_cfg = [
        # params that usually won't change
        "mw_channel",  # MW channel
        "mw_nqz",  # 1 at 1405 MHz
        "reps",
        "pmod_out_pin",  # should be 0 for PMOD0_0
        "pmod_out_pulse_width_treg",  # 50ns is reasonable
        "pmod_out_trig_delay_treg",  # delay between trigger and pulse seq start
        "inherent_trigger_to_pulses_delay_treg",  # should be 209.27ns
        "pulse_seq_delay_treg",  # delay between sequence end and next trigger start

        # for the normal pulse part
        "mw_gain",  # MW gain
        "freq_freg",  # microwave freq
        "mw_pi2_tdds",  # length of pi/2 pulse

        "RF_guard_tdds",
        "C13_measurement_delay_tdds",
        "delay_tdds_gate_crxpi2",
        "n_cpmg_gate_crxpi2",
        "RF_duration_tdds",
    ]

    def initialize(self):
        self.validate_rabi_parameters(
            self.cfg.mw_pi2_tdds, self.cfg.delay_tdds_gate_crxpi2,
            self.cfg.n_cpmg_gate_crxpi2, self.cfg.RF_duration_tdds,
            self.cfg.RF_guard_tdds, self.cfg.C13_measurement_delay_tdds, self.cfg.reps)
        gen = self.soccfg['gens'][self.cfg.mw_channel]
        if gen['samps_per_clk'] != 16:
            raise ValueError("Direct RF Rabi requires the existing 16-offset MW generator.")
        tproc = self.soccfg['tprocs'][0]
        if tproc['f_time'] != 307.2 or gen['f_fabric'] != 307.2:
            raise ValueError("Rabi timing requires the reviewed 307.2 MHz tProc/generator clocks.")
        q = self.cfg.mw_pi2_tdds
        half_packet = max((q + 30) // 16, 3)
        pi_packet = max((2*q + 30) // 16, 3)
        if pi_packet >= 2**16 or 16*16*(half_packet + pi_packet) > gen['maxlen']:
            raise ValueError("The 16 fine-offset MW envelopes exceed generator memory/packet limits.")
        max_chunks = tproc['pmem_size']
        chunks = sum((int(d) // 16 + 2**29 - 1) // 2**29 for d in
                     (max(0, 2*self.cfg.RF_guard_tdds + self.cfg.RF_duration_tdds - self.cfg.delay_tdds_gate_crxpi2),
                      self.cfg.C13_measurement_delay_tdds))
        if chunks >= max_chunks:
            raise ValueError("Long-delay chunks alone exceed tProc program memory.")
        self.init()
        self.synci(200)  # give processor some time to configure pulses

    @staticmethod
    def validate_rabi_parameters(q, tau, n_pi2, rf_duration, guard_delay, repump_delay, reps):
        """Host-side checks; no instructions are added to the MW pulse loop."""
        values = dict(mw_pi2_tdds=q, delay_tdds_gate_crxpi2=tau,
                      n_cpmg_gate_crxpi2=n_pi2, RF_duration_tdds=rf_duration,
                      RF_guard_tdds=guard_delay, C13_measurement_delay_tdds=repump_delay,
                      reps=reps)
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer.")
            if value < (0 if name in ('RF_duration_tdds', 'RF_guard_tdds', 'C13_measurement_delay_tdds') else 1):
                raise ValueError(f"{name} is outside its nonnegative/positive range.")
        # Keep StandardOps' existing rounding for odd q: MW pi centers are
        # half a TDDS sample earlier than the half-pulse-defined boundaries.
        # It is the same offset in every DDRF gate.
        half_packet = 16 * max((q + 30) // 16, 3)
        pi_packet = 16 * max((2*q + 30) // 16, 3)
        # The electron pi is tau + repump after the last swap pi.
        # Its coarse delay must clear the full previous padded pi packet.
        if tau < max(half_packet + q//2, pi_packet):
            raise ValueError("Gate tau is too short for nonnegative padded MW delays.")
        # StandardOps uses immediate additions and a signed fine accumulator.
        if 2*tau + 15 >= 2**30 or max(n_pi2, reps) >= 2**30:
            raise ValueError("Gate tau/count exceeds the safe tProc v1 immediate range.")

    def add_long_delay(self, delay_tdds):
        """Advance coarse time in safe immediates; preserve the fine accumulator.

        QICK 0.2.302 emits mathi for register += immediate. Its positive signed
        immediate limit is 2**30-1, about 218 ms in TDDS units. The register
        itself is 32 bits. synci advances the scheduling reference, not CPU time.
        This runs during assembly generation, not as an FPGA while loop.
        """
        if isinstance(delay_tdds, bool) or not isinstance(delay_tdds, Integral) or delay_tdds < 0:
            raise ValueError("Long delay must be a nonnegative integer TDDS count.")
        coarse_treg, remaining = divmod(int(delay_tdds), self.samps_per_clk)
        chunk_limit = 2**29
        while coarse_treg:
            chunk = min(coarse_treg, chunk_limit)
            self.synci(chunk)
            coarse_treg -= chunk
        # Do not reset: the last pulse's offset and packet-tail correction survive.
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', remaining)

    def body(self):
        e_corr = float(getattr(self.cfg, "e_phase_corr_pdegrees", 0.0)) % 360
        self.pmod_trigger_sequence()
        self.tdds_offset_register.reset()

        # NUCLEAR SPIN INITIALIZATION
        # e RY(pi/2)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg, gain=self.cfg.mw_gain, phase=self.deg2reg(90))
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CROTX(pi/2)
        self.cpmg_xy8_gate(gate_index=0, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2)

        # e RX(pi/2), + e_corr
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg, gain=self.cfg.mw_gain, phase=self.deg2reg(e_corr))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CROTY(-+pi/2)
        self.cpmg_xy8_gate(gate_index=1, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2)

        # wait for optical pump
        self.add_long_delay(self.cfg.C13_measurement_delay_tdds)

        # e RX(pi)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="pi_0", freq=self.cfg.freq_freg, gain=self.cfg.mw_gain, phase=self.deg2reg(0))
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', self.cfg.delay_tdds_gate_crxpi2 - self.pi_to_pi_correction_tdds - self.pi_len_unused_tdds)
        # Coarse delay in treg units.
        self.bitwi(
            self.tdds_offset_register.page,
            self.treg_offset_register.addr,
            self.tdds_offset_register.addr,
            ">>",
            4,  # initialize() verifies 16 samples per clock
        )

        # Fine offset in tdds units.
        self.bitwi(
            self.tdds_offset_register.page,
            self.tdds_offset_register.addr,
            self.tdds_offset_register.addr,
            "&",
            self.samps_per_clk - 1,
        )

        # Waveform select from fine offset.
        self.address_register.set_to(
            self.tdds_offset_register,
            '*',
            self.pi_waveform_len_treg + self.half_pi_waveform_len_treg,
            physical_unit=False,
        )
        self.address_register.set_to(
                self.address_register,
                '+',
                self.half_pi_waveform_len_treg,
                physical_unit=False,
            )
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # No superposition-preparation gate: the nucleus enters the swept
        # direct RF pulse in Z. Electron |1> stays fixed throughout the drive.
        # The next helper counts 2*tau from the electron pi; subtract one tau
        # so the basis-rotation gate starts after guard + RF(T) + guard.
        first_delay = 2*self.cfg.RF_guard_tdds + self.cfg.RF_duration_tdds - self.cfg.delay_tdds_gate_crxpi2
        if first_delay >= 0:
            self.add_long_delay(first_delay)
        else:
            self.tdds_offset_register.set_to(self.tdds_offset_register, '+', first_delay)

        # Nuclear RX(+pi/2): the host selects unconditional DDRF with RF phase 0.
        self.cpmg_xy8_gate(gate_index=2, pi_2_pulse_before=False, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2)

        # e RY(-pi/2): begin the nuclear-to-electron population mapping.
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg, gain=self.cfg.mw_gain, phase=self.deg2reg(-90))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CRY(-/+pi/2): the host selects -Y, including common-Z compensation.
        self.cpmg_xy8_gate(gate_index=3, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2)

        # e RX(pi/2), + e_corr
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg, gain=self.cfg.mw_gain, phase=self.deg2reg(e_corr))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all(self.cfg.pulse_seq_delay_treg)
