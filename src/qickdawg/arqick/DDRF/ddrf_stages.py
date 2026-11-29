'''
DDRF stages, written once and played by both sides.
DDRFStages holds the stages (the gate lists of the Efficient Code Gate Order and Logical State Tomography docs).
Every stage is built from four calls:
    e_pulse(phase_deg, pi=False)                                MW pulse on the electron: a pi/2, or a pi
    ddrf_gate(qubit, n, axis, conditional_gate, amplitude)      DDRF gate on q1 or q2: XY8 train (MW) + RF pulses
    frame_update(qubit, angle_deg)                              n RZ on a 13C: shifts the phase of its later RF pulses
    repump_wait()                                               red re-pump of the electron (the lasers are in ARTIQ)
DDRFStagesQick (below) plays them as MW pulses on QICK. ARQICK_DDRF_Stages (arqick_artiq_ddrf_stages.py) plays the same
stages as the siglent RF waveform and the laser timing, so the MW and RF halves of a stage always match.
q1 = the 13C with the larger |A_par| (helper), q2 = the other 13C (data). RF axis psi: (cos psi, sin psi), 0 = x,
pi/2 = y; the CROTY(-+pi/2) of the reduced swap sits at -pi/2.
'''
import numpy as np


class DDRFStages:
    # STAGE 2
    def nuclear_spin_initialization(self, qubit):
        # reduced swap on one 13C: leaves it in up, then the red re-pump puts the electron back in ms=0
        n_cpmg_crxpi2 = self.n_cpmg_crxpi2_q1 if qubit == "q1" else self.n_cpmg_crxpi2_q2

        # e RY(pi/2)
        self.e_pulse(90)

        # e-n CROTX(pi/2)
        self.ddrf_gate(qubit, n_cpmg_crxpi2, 0)

        # e RX(pi/2)
        self.e_pulse(0)

        # e-n CROTY(-+pi/2)
        self.ddrf_gate(qubit, n_cpmg_crxpi2, -np.pi / 2)

        # wait for optical pump (red A1)
        self.repump_wait()

    # STAGE 3
    def prep_starting_states(self):
        # q1 to chi1, then the state to store goes on the electron (q2 is already in up)
        # n RY(a - 180) on q1 (a - 180 is negative: a turn about -y)
        self.ddrf_gate("q1", self.n_cpmg_chi1_q1, -np.pi / 2, conditional_gate=False, amplitude=self.amp_chi1_q1)

        # e RY(pi/2): (|0> + |1>)/sqrt2
        self.e_pulse(90)

    # STAGE 4
    def prep_logical_state(self):
        # encoding (thesis Fig. 5-4), no readout or reset
        # n RY(-tilt_m) on q1 (step 1)
        self.ddrf_gate("q1", self.n_cpmg_tilt_m_q1, -np.pi / 2, conditional_gate=False, amplitude=self.amp_tilt_m_q1)

        # e-n CROTX(pi/2) on q1 (step 2)
        self.ddrf_gate("q1", self.n_cpmg_crxpi2_q1, 0)

        # n RX(pi/2) on q1 (step 3)
        self.ddrf_gate("q1", self.n_cpmg_rxpi2_q1, 0, conditional_gate=False)

        # n RY(tilt_m) on q1 (step 4)
        self.ddrf_gate("q1", self.n_cpmg_tilt_m_q1, np.pi / 2, conditional_gate=False, amplitude=self.amp_tilt_m_q1)

        # e-n CROTX(pi/2) on q2 (step 5, start of the SWAP)
        self.ddrf_gate("q2", self.n_cpmg_crxpi2_q2, 0)

        # e R-X(pi/2) (step 6a)
        self.e_pulse(180)

        # e RY(pi) (step 6b)
        self.e_pulse(90, pi=True)

        # n RZ(pi/2) on q2 (step 6c): frame update, no pulse
        self.frame_update("q2", 90)

        # e-n CROTX(pi/2) on q2 (step 7)
        self.ddrf_gate("q2", self.n_cpmg_crxpi2_q2, 0)

        # e RX(pi/2) (step 8a)
        self.e_pulse(0)

        # e RY(pi/2) (step 8b)
        self.e_pulse(90)

        # n RX(pi/2) on q2 (step 8c)
        self.ddrf_gate("q2", self.n_cpmg_rxpi2_q2, 0, conditional_gate=False)

        # n RZ(pi/2) on q2 (step 8d): frame update
        self.frame_update("q2", 90)

        # e-n CROTX(pi/2) on q2 (step 9, end of the SWAP): electron back in ms=0
        self.ddrf_gate("q2", self.n_cpmg_crxpi2_q2, 0)

        # n RZ(-pi/2) on q2 (step 10): frame update
        self.frame_update("q2", -90)

    # STAGE 5: one measurement setting per set of runs. <P> = 2 x (fraction of runs with a photon) - 1
    def tomography(self, setting):
        # the measurement setting picked in the ARTIQ GUI: XX, XZ, YY, ZX or ZZ
        tomographies = {"XX": self.xx_tomography, "XZ": self.xz_tomography, "YY": self.yy_tomography,
                        "ZX": self.zx_tomography, "ZZ": self.zz_tomography}
        tomographies[setting]()

    def xx_tomography(self):
        # 5a XX
        # e RY(pi/2)
        self.e_pulse(90)

        # e-n CROTX(pi/2) on q1
        self.ddrf_gate("q1", self.n_cpmg_crxpi2_q1, 0)

        # n RX(-pi/2) on q1 (with the gate above: X on q1 if ms=-1)
        self.ddrf_gate("q1", self.n_cpmg_rxpi2_q1, np.pi, conditional_gate=False)

        # e-n CROTX(pi/2) on q2
        self.ddrf_gate("q2", self.n_cpmg_crxpi2_q2, 0)

        # n RX(-pi/2) on q2 (X on q2 if ms=-1)
        self.ddrf_gate("q2", self.n_cpmg_rxpi2_q2, np.pi, conditional_gate=False)

        # e RY(pi/2), then the red spin readout (ARTIQ)
        self.e_pulse(90)

    def xz_tomography(self):
        # 5b XZ
        # e RY(pi/2)
        self.e_pulse(90)

        # e-n CROTX(pi/2) on q1
        self.ddrf_gate("q1", self.n_cpmg_crxpi2_q1, 0)

        # n RX(-pi/2) on q1 (X on q1 if ms=-1)
        self.ddrf_gate("q1", self.n_cpmg_rxpi2_q1, np.pi, conditional_gate=False)

        # n RY(pi/2) on q2: turns q2 so its z axis lies along x
        self.ddrf_gate("q2", self.n_cpmg_rxpi2_q2, np.pi / 2, conditional_gate=False)

        # e-n CROTX(pi/2) on q2
        self.ddrf_gate("q2", self.n_cpmg_crxpi2_q2, 0)

        # n RX(-pi/2) on q2
        self.ddrf_gate("q2", self.n_cpmg_rxpi2_q2, np.pi, conditional_gate=False)

        # n RY(-pi/2) on q2: turns q2 back (with the three above: Z on q2 if ms=-1)
        self.ddrf_gate("q2", self.n_cpmg_rxpi2_q2, -np.pi / 2, conditional_gate=False)

        # e RY(pi/2), then the red spin readout (ARTIQ)
        self.e_pulse(90)

    def yy_tomography(self):
        # 5c YY
        # e RY(pi/2)
        self.e_pulse(90)

        # e-n CROTY(pi/2) on q1
        self.ddrf_gate("q1", self.n_cpmg_crxpi2_q1, np.pi / 2)

        # n RY(-pi/2) on q1 (with the gate above: Y on q1 if ms=-1)
        self.ddrf_gate("q1", self.n_cpmg_rxpi2_q1, -np.pi / 2, conditional_gate=False)

        # e-n CROTY(pi/2) on q2
        self.ddrf_gate("q2", self.n_cpmg_crxpi2_q2, np.pi / 2)

        # n RY(-pi/2) on q2 (Y on q2 if ms=-1)
        self.ddrf_gate("q2", self.n_cpmg_rxpi2_q2, -np.pi / 2, conditional_gate=False)

        # e RY(pi/2), then the red spin readout (ARTIQ)
        self.e_pulse(90)

    def zx_tomography(self):
        # 5d ZX
        # e RY(pi/2)
        self.e_pulse(90)

        # n RY(pi/2) on q1: turns q1 so its z axis lies along x
        self.ddrf_gate("q1", self.n_cpmg_rxpi2_q1, np.pi / 2, conditional_gate=False)

        # e-n CROTX(pi/2) on q1
        self.ddrf_gate("q1", self.n_cpmg_crxpi2_q1, 0)

        # n RX(-pi/2) on q1
        self.ddrf_gate("q1", self.n_cpmg_rxpi2_q1, np.pi, conditional_gate=False)

        # n RY(-pi/2) on q1: turns q1 back (with the three above: Z on q1 if ms=-1)
        self.ddrf_gate("q1", self.n_cpmg_rxpi2_q1, -np.pi / 2, conditional_gate=False)

        # e-n CROTX(pi/2) on q2
        self.ddrf_gate("q2", self.n_cpmg_crxpi2_q2, 0)

        # n RX(-pi/2) on q2 (X on q2 if ms=-1)
        self.ddrf_gate("q2", self.n_cpmg_rxpi2_q2, np.pi, conditional_gate=False)

        # e RY(pi/2), then the red spin readout (ARTIQ)
        self.e_pulse(90)

    def zz_tomography(self):
        # 5e ZZ
        # e RY(pi/2)
        self.e_pulse(90)

        # n RY(pi/2) on q1: turns q1 so its z axis lies along x
        self.ddrf_gate("q1", self.n_cpmg_rxpi2_q1, np.pi / 2, conditional_gate=False)

        # e-n CROTX(pi/2) on q1
        self.ddrf_gate("q1", self.n_cpmg_crxpi2_q1, 0)

        # n RX(-pi/2) on q1
        self.ddrf_gate("q1", self.n_cpmg_rxpi2_q1, np.pi, conditional_gate=False)

        # n RY(-pi/2) on q1: turns q1 back (Z on q1 if ms=-1)
        self.ddrf_gate("q1", self.n_cpmg_rxpi2_q1, -np.pi / 2, conditional_gate=False)

        # n RY(pi/2) on q2: turns q2 so its z axis lies along x
        self.ddrf_gate("q2", self.n_cpmg_rxpi2_q2, np.pi / 2, conditional_gate=False)

        # e-n CROTX(pi/2) on q2
        self.ddrf_gate("q2", self.n_cpmg_crxpi2_q2, 0)

        # n RX(-pi/2) on q2
        self.ddrf_gate("q2", self.n_cpmg_rxpi2_q2, np.pi, conditional_gate=False)

        # n RY(-pi/2) on q2: turns q2 back (Z on q2 if ms=-1)
        self.ddrf_gate("q2", self.n_cpmg_rxpi2_q2, -np.pi / 2, conditional_gate=False)

        # e RY(pi/2), then the red spin readout (ARTIQ)
        self.e_pulse(90)


class DDRFStagesQick(DDRFStages):
    # the stages read these cfg keys, so a program that uses them lists them in its required_cfg (config_stages() in
    # the ARTIQ file sets them): C13_measurement_delay_tdds, delay_tdds_gate_crxpi2_q1/q2, n_cpmg_gate_crxpi2_q1/q2,
    # n_cpmg_gate_rxpi2_q1/q2, n_cpmg_gate_chi1_q1, n_cpmg_gate_tilt_m_q1

    def start_stages(self):
        # call in body() right after tdds_offset_register.reset(). the stages use the ARTIQ names for the pulse counts
        self.n_cpmg_crxpi2_q1 = self.cfg.n_cpmg_gate_crxpi2_q1
        self.n_cpmg_crxpi2_q2 = self.cfg.n_cpmg_gate_crxpi2_q2
        self.n_cpmg_rxpi2_q1 = self.cfg.n_cpmg_gate_rxpi2_q1
        self.n_cpmg_rxpi2_q2 = self.cfg.n_cpmg_gate_rxpi2_q2
        self.n_cpmg_chi1_q1 = self.cfg.n_cpmg_gate_chi1_q1
        self.n_cpmg_tilt_m_q1 = self.cfg.n_cpmg_gate_tilt_m_q1
        self.amp_chi1_q1 = self.amp_tilt_m_q1 = 1.0  # RF amplitudes: only the ARTIQ (RF) side uses them

        # each MW pulse is placed from what was played just before it
        self.mw_last = "start"  # "start", "e_half" (e pi/2), "e_pi" (e pi) or "ddrf" (an XY8 train)
        self.mw_last_tau = 0  # tau of the last XY8 train
        self.mw_gate_index = 0  # label number of the next XY8 train

    def e_pulse(self, phase_deg, pi=False):
        # MW pulse on the electron. the first pulse plays straight away; after a DDRF gate it goes tau after the last
        # pi pulse (as in the spin echo code); right after another e pulse it starts where that pulse's half_pi
        # waveform ends, with the same fine offset
        if self.mw_last == "e_pi" or (pi and self.mw_last != "e_half"):
            raise ValueError("an e pi pulse is only set up right after an e pi/2, and nothing is set up after an e pi")
        self.set_pulse_registers(ch=self.cfg.mw_channel, waveform="pi_0" if pi else "half_pi_0", freq=self.cfg.freq_freg,
                                 gain=self.cfg.mw_gain, phase=self.deg2reg(phase_deg))
        if self.mw_last == "ddrf":
            self.offset_computations(pi2_after=True, delay_tau_tdds=self.mw_last_tau)
            self.sync(self.treg_offset_register.page, self.treg_offset_register.addr)
        if self.mw_last == "e_half":
            self.address_register.set_to(self.tdds_offset_register, '*',
                                         self.pi_waveform_len_treg + self.half_pi_waveform_len_treg, physical_unit=False)
        if self.mw_last == "e_half" and pi:
            self.address_register.set_to(self.address_register, '+', self.half_pi_waveform_len_treg, physical_unit=False)
        self.pulse(ch=self.cfg.mw_channel)
        self.sync_all()
        self.mw_last = "e_pi" if pi else "e_half"

    def ddrf_gate(self, qubit, n, axis=0.0, conditional_gate=True, amplitude=1.0):
        # MW half of a DDRF gate: an XY8 train of n pi pulses with that 13C's tau (axis, conditional_gate and amplitude
        # only set the RF, in ARTIQ). its first pi pulse comes tau after an e pi/2 or the centre of an e pi, or
        # tau_last + tau after the last pi pulse of the train before it
        if self.mw_last == "start":
            raise ValueError("a sequence has to start with an e pulse")
        tau = self.cfg.delay_tdds_gate_crxpi2_q1 if qubit == "q1" else self.cfg.delay_tdds_gate_crxpi2_q2
        if self.mw_last == "e_pi":
            self.tdds_offset_register.set_to(self.tdds_offset_register, '-', tau)
        if self.mw_last == "ddrf" and self.mw_last_tau != tau:
            self.tdds_offset_register.set_to(self.tdds_offset_register, '+', self.mw_last_tau)
            self.tdds_offset_register.set_to(self.tdds_offset_register, '-', tau)
        self.cpmg_xy8_gate(gate_index=self.mw_gate_index, pi_2_pulse_before=self.mw_last == "e_half", delay_tau_tdds=tau,
                           n_cpmg_pulses=n)
        self.mw_last = "ddrf"
        self.mw_last_tau = tau
        self.mw_gate_index += 1

    def frame_update(self, qubit, angle_deg):
        # a frame update is only a phase shift of that 13C's later RF pulses, so there is nothing to play on the MW side
        pass

    def repump_wait(self):
        # the MW waits while ARTIQ re-pumps the electron (red A1). measured from the end of the last DDRF gate
        if self.mw_last != "ddrf":
            raise ValueError("a re-pump wait is only set up after a DDRF gate")
        self.tdds_offset_register.set_to(self.tdds_offset_register, '+', self.cfg.C13_measurement_delay_tdds)