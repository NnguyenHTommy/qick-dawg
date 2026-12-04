'''
Nuclear Hahn echo with reduced swap and a direct RF nuclear pi pulse.

delay_tdds is EACH free wait tau: total free evolution is 2 * delay_tdds.
An electron RX(pi) after nuclear preparation selects ms=-1 throughout the RF echo.
Use calibrated multiples-of-four N and electron RY(-pi/2) for tomography.
'''

from numbers import Integral

from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram
from qickdawg.arqick.standard_ops import StandardOps

class SpinEchoNuclearXSwapDirectRF(StandardOps, NVAveragerProgram):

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

        "delay_tdds",
        "C13_measurement_delay_tdds",
        "delay_tdds_gate_crxpi2",
        "n_cpmg_gate_crxpi2",
        "RF_pi_duration_tdds",
    ]

    def initialize(self):
        self.validate_echo_parameters(
            self.cfg.mw_pi2_tdds, self.cfg.delay_tdds_gate_crxpi2,
            self.cfg.n_cpmg_gate_crxpi2, self.cfg.RF_pi_duration_tdds,
            self.cfg.delay_tdds, self.cfg.C13_measurement_delay_tdds, self.cfg.reps)
        gen = self.soccfg['gens'][self.cfg.mw_channel]
        if gen['samps_per_clk'] != 16:
            raise ValueError("DDRF spin echo requires the existing 16-offset MW generator.")
        tproc = self.soccfg['tprocs'][0]
        if tproc['f_time'] != 307.2 or gen['f_fabric'] != 307.2:
            raise ValueError("Echo timing requires the reviewed 307.2 MHz tProc/generator clocks.")
        q = self.cfg.mw_pi2_tdds
        half_packet = max((q + 30) // 16, 3)
        pi_packet = max((2*q + 30) // 16, 3)
        if pi_packet >= 2**16 or 16*16*(half_packet + pi_packet) > gen['maxlen']:
            raise ValueError("The 16 fine-offset MW envelopes exceed generator memory/packet limits.")
        max_chunks = tproc['pmem_size']
        chunks = sum((int(d) // 16 + 2**29 - 1) // 2**29 for d in
                     (2*self.cfg.delay_tdds + self.cfg.RF_pi_duration_tdds - 16*pi_packet,
                      self.cfg.C13_measurement_delay_tdds))
        if chunks >= max_chunks:
            raise ValueError("Long-delay chunks alone exceed tProc program memory.")
        self.init()
        self.synci(200)  # give processor some time to configure pulses

    @staticmethod
    def validate_echo_parameters(q, tau, n_pi2, rf_pi_duration, wait_delay, repump_delay, reps):
        """Host-side checks; no instructions are added to the MW pulse loop."""
        values = dict(mw_pi2_tdds=q, delay_tdds_gate_crxpi2=tau,
                      n_cpmg_gate_crxpi2=n_pi2, RF_pi_duration_tdds=rf_pi_duration,
                      delay_tdds=wait_delay, C13_measurement_delay_tdds=repump_delay,
                      reps=reps)
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer.")
            if value < (0 if name in ('delay_tdds', 'C13_measurement_delay_tdds') else 1):
                raise ValueError(f"{name} is outside its nonnegative/positive range.")
        # Keep StandardOps' existing rounding for odd q: MW pi centers are
        # half a TDDS sample earlier than the half-pulse-defined boundaries.
        # It is the same offset in every gate; the echo remains symmetric.
        half_packet = 16 * max((q + 30) // 16, 3)
        pi_packet = 16 * max((2*q + 30) // 16, 3)
        # The extra electron pi is only tau after the last preparation pi.
        # Its coarse delay must clear the full previous padded pi packet.
        if tau < max(half_packet + q//2, pi_packet):
            raise ValueError("Gate tau is too short for nonnegative padded MW delays.")
        # Reserve a full padded pi packet before converting the last pi-to-half
        # separation. This keeps the final coarse delay nonnegative even when
        # the long interval has already advanced through synci chunks.
        if 2*wait_delay + rf_pi_duration < pi_packet:
            raise ValueError("Direct RF echo interval is too short for the padded MW packet.")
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
        self.pmod_trigger_sequence()
        self.tdds_offset_register.reset()

        # NUCLEAR SPIN INITIALIZATION
        # e RY(pi/2)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg, gain=self.cfg.mw_gain, phase=self.deg2reg(90))
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CROTX(pi/2)
        self.cpmg_xy8_gate(gate_index=0, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2)

        # e RX(pi/2)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg, gain=self.cfg.mw_gain, phase=self.deg2reg(0))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CROTY(-+pi/2)
        self.cpmg_xy8_gate(gate_index=1, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2)

        # wait for optical pump
        self.add_long_delay(self.cfg.C13_measurement_delay_tdds)

        # e-n CROTX(pi/2)
        self.cpmg_xy8_gate(gate_index=2, pi_2_pulse_before=False, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2)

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

        # No electron pulses during tau - RF(pi) - tau: the electron stays
        # in ms=-1. The Siglent supplies the direct nuclear rotation.
        reserved_tdds = self.pi_len_tdds + self.pi_len_unused_tdds
        self.add_long_delay(2*self.cfg.delay_tdds + self.cfg.RF_pi_duration_tdds - reserved_tdds)

        # e RY(-pi/2): preserve the normal echo readout sign for ms=-1.
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg, gain=self.cfg.mw_gain, phase=self.deg2reg(-90))
        self.offset_computations(pi2_after=True, delay_tau_tdds=reserved_tdds)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CROTX(pi/2)
        self.cpmg_xy8_gate(gate_index=3, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2)

        # e RX(pi/2)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg, gain=self.cfg.mw_gain, phase=self.deg2reg(0))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all(self.cfg.pulse_seq_delay_treg)
