'''
Spin echo nuclear X with reduced swap in beginning with DDRF
'''

from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram
from qickdawg.arqick.standard_ops import StandardOps

class SpinEchoNuclearXSwapDDRF(StandardOps, NVAveragerProgram):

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
        "n_cpmg_gate_crxpi",
    ]

    def initialize(self):
        self.init()
        self.synci(200)  # give processor some time to configure pulses

    def add_long_delay(self, delay_tdds):
        # tdds_offset_register counts in DDS samples (0.2035 ns), so a few hundred ms of delay runs
        # it into the 32-bit register ceiling at 2**31-1 tdds = 437 ms. only the bottom 4 bits are
        # ever used as a fine offset, everything above is shifted right by 4 and handed to sync as
        # whole tProc clocks. so send the whole-clock part straight to the timeline with synci and
        # keep only the 0..15 remainder in the register. that is arithmetically identical (subtracting
        # a multiple of 16 leaves the low 4 bits untouched) and moves the ceiling to 2**30 tProc
        # clocks, about 3.5 s. small or negative values still go through the register as before.
        remaining = int(round(delay_tdds))
        print("remaining", remaining)
        if remaining >= self.samps_per_clk:
            coarse_treg = remaining // self.samps_per_clk
            print("coarse_treg", coarse_treg)
            remaining = remaining - coarse_treg * self.samps_per_clk
            print("remaining", remaining)
            chunk_limit = 2**29
            print("chunk_limit", chunk_limit)
            while coarse_treg > chunk_limit:
                self.synci(chunk_limit)
                coarse_treg -= chunk_limit
                print("coarse_treg", coarse_treg)
            self.synci(coarse_treg)
            print("coarse_treg", coarse_treg)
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
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', self.cfg.C13_measurement_delay_tdds)
        
        # e-n CROTX(pi/2)
        self.cpmg_xy8_gate(gate_index=2, pi_2_pulse_before=False, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2)
        # first free precession tau
        self.add_long_delay(self.cfg.delay_tdds)

        # e-n CROTY(pi) echo pulse
        self.cpmg_xy8_gate(gate_index=4, pi_2_pulse_before=False, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2, n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi)

        # second free precession tau
        self.add_long_delay(self.cfg.delay_tdds)

       # e RY(pi/2)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg, gain=self.cfg.mw_gain, phase=self.deg2reg(90))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2)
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