from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram
from qickdawg.arqick.standard_ops import StandardOps


class EfficientQECDDRF(StandardOps, NVAveragerProgram):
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

        "C13_measurement_delay_tdds",
        "delay_tdds_gate_crxpi2_q1",  # tau of every DDRF gate on q1
        "delay_tdds_gate_crxpi2_q2",  # tau of every DDRF gate on q2
        "n_cpmg_gate_crxpi2_q1",  # conditional pi/2 on q1 (e-n gate)
        "n_cpmg_gate_crxpi2_q2",  # conditional pi/2 on q2
        "n_cpmg_gate_rxpi2_q1",  # unconditional pi/2 on q1 (n gate)
        "n_cpmg_gate_rxpi2_q2",  # unconditional pi/2 on q2
        "n_cpmg_gate_chi1_q1",  # n RY(a - 180) on q1, stage 3
        "n_cpmg_gate_tilt_m_q1",  # n RY(-+tilt_m) on q1, stage 4
        "n_cpmg_gate_meas_q1",  # all of q1's gates in the measurement setting
        "n_cpmg_gate_meas_q2",  # all of q2's gates in the measurement setting
    ]

    def initialize(self):
        self.init()
        self.synci(200)  # give processor some time to configure pulses

    def body(self):
        self.pmod_trigger_sequence()
        self.tdds_offset_register.reset()

        # STAGE 2: NUCLEAR SPIN INITIALIZATION OF q1 (reduced swap, leaves q1 in up)
        # e RY(pi/2)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(90))
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CROTX(pi/2) on q1
        self.cpmg_xy8_gate(gate_index=0, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q1,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2_q1)

        # e RX(pi/2)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(0))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q1)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CROTY(-+pi/2) on q1
        self.cpmg_xy8_gate(gate_index=1, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q1,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2_q1)

        # wait for optical pump (electron back to ms=0, q1 stays in up)
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', self.cfg.C13_measurement_delay_tdds)

        # STAGE 2: NUCLEAR SPIN INITIALIZATION OF q2
        # e RY(pi/2)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(90))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q1)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CROTX(pi/2) on q2
        self.cpmg_xy8_gate(gate_index=2, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2_q2)

        # e RX(pi/2)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(0))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CROTY(-+pi/2) on q2
        self.cpmg_xy8_gate(gate_index=3, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2_q2)

        # wait for optical pump (electron back to ms=0, q1 and q2 in up)
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', self.cfg.C13_measurement_delay_tdds)

        # STAGE 3: STARTING STATES
        # n RY(a - 180) on q1, takes up to chi1 (electron in ms=0). switch from q2's tau to q1's tau first
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', self.cfg.delay_tdds_gate_crxpi2_q2)
        self.tdds_offset_register.set_to(self.tdds_offset_register, '-', self.cfg.delay_tdds_gate_crxpi2_q1)
        self.cpmg_xy8_gate(gate_index=4, pi_2_pulse_before=False, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q1,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_chi1_q1)

        # e R-Y(pi/2): puts the state to store on the electron. This is the doc's e RY(pi/2) times the e RY(pi) of
        # stage 4 step 6, moved up to here (RY(pi) RY(pi/2) = R-Y(pi/2)) so that no two MW pulses sit back to back.
        # The conditional gates that RY(pi) moved past (stage 4 steps 2 and 5) have their RF sign flipped in the ARTIQ file
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(270))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q1)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # STAGE 4: ENCODING (thesis Fig. 5-4, no readout or reset)
        # n RY(-tilt_m) on q1
        self.cpmg_xy8_gate(gate_index=5, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q1,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_tilt_m_q1)

        # e-n CROTX(-pi/2) on q1
        self.cpmg_xy8_gate(gate_index=6, pi_2_pulse_before=False, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q1,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2_q1)

        # n RX(pi/2) on q1
        self.cpmg_xy8_gate(gate_index=7, pi_2_pulse_before=False, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q1,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_rxpi2_q1)

        # n RY(tilt_m) on q1
        self.cpmg_xy8_gate(gate_index=8, pi_2_pulse_before=False, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q1,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_tilt_m_q1)

        # e-n CROTX(-pi/2) on q2, start of the SWAP. switch from q1's tau to q2's tau first
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', self.cfg.delay_tdds_gate_crxpi2_q1)
        self.tdds_offset_register.set_to(self.tdds_offset_register, '-', self.cfg.delay_tdds_gate_crxpi2_q2)
        self.cpmg_xy8_gate(gate_index=9, pi_2_pulse_before=False, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2_q2)

        # e RX(pi/2): the doc's e R-X(pi/2) then e RY(pi), with the RY(pi) moved to stage 3 (n RZ(pi/2) on q2 is in the RF)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(0))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CROTX(pi/2) on q2
        self.cpmg_xy8_gate(gate_index=10, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2_q2)

        # e RX(pi/2): first MW pulse of step 8
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(0))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # n RX(pi/2) on q2 (unconditional, so it can sit between the two MW pulses of step 8; n RZ(pi/2) is in the RF)
        self.cpmg_xy8_gate(gate_index=11, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_rxpi2_q2)

        # e RY(pi/2): second MW pulse of step 8
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(90))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # e-n CROTX(pi/2) on q2, end of the SWAP: electron back in ms=0 (n RZ(-pi/2) on q2 is in the RF)
        self.cpmg_xy8_gate(gate_index=12, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_crxpi2_q2)

        # STAGE 5: MEASURE ONE OPERATOR (XX, XZ, YY, ZX or ZZ, set in the ARTIQ file)
        # e RY(pi/2)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(90))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()

        # q1's gates of the setting (2 gates for X or Y, 4 for Z) as one XY8 train, the RF sets what each gate does
        self.cpmg_xy8_gate(gate_index=13, pi_2_pulse_before=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q1,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_meas_q1)

        # q2's gates of the setting. switch from q1's tau to q2's tau first
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', self.cfg.delay_tdds_gate_crxpi2_q1)
        self.tdds_offset_register.set_to(self.tdds_offset_register, '-', self.cfg.delay_tdds_gate_crxpi2_q2)
        self.cpmg_xy8_gate(gate_index=14, pi_2_pulse_before=False, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2,
                           n_cpmg_pulses=self.cfg.n_cpmg_gate_meas_q2)

        # e RY(pi/2), then the red spin readout (ARTIQ)
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(90))
        self.offset_computations(pi2_after=True, delay_tau_tdds=self.cfg.delay_tdds_gate_crxpi2_q2)
        self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all(self.cfg.pulse_seq_delay_treg)