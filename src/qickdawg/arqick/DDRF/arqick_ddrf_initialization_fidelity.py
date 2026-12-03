'''
Nuclear spin initialization fidelity (Stage Benchmark Test 1) with DDRF
Stages 1-2 of the Efficient Code Gate Order doc (reduced swap init of q1, then q2), then one Z measurement setting:
ZI (q1), IZ (q2) or ZZ (both). All three should read +1 (a photon every run).
The stages are in ddrf_stages.py, shared with the ARTIQ file, which plays the same stages as RF.
'''

from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram
from qickdawg.arqick.standard_ops import StandardOps
from qickdawg.arqick.DDRF.ddrf_stages import DDRFStagesQick


class InitializationFidelityDDRF(DDRFStagesQick, StandardOps, NVAveragerProgram):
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

        # for the DDRF stages (ddrf_stages.py), set by config_stages() in the ARTIQ file
        "C13_measurement_delay_tdds",
        "delay_tdds_gate_crxpi2_q1",  # tau of every DDRF gate on q1
        "delay_tdds_gate_crxpi2_q2",  # tau of every DDRF gate on q2
        "n_cpmg_gate_crxpi2_q1",  # conditional pi/2 on q1 (e-n gate)
        "n_cpmg_gate_crxpi2_q2",  # conditional pi/2 on q2
        "n_cpmg_gate_rxpi2_q1",  # unconditional pi/2 on q1 (n gate)
        "n_cpmg_gate_rxpi2_q2",  # unconditional pi/2 on q2
        "n_cpmg_gate_chi1_q1",  # n RY(a - 180) on q1, stage 3 (not played here)
        "n_cpmg_gate_tilt_m_q1",  # n RY(-+tilt_m) on q1, stage 4 (not played here)

        "tomography_setting",  # ZI, IZ or ZZ
    ]

    def initialize(self):
        self.init()
        self.synci(200)  # give processor some time to configure pulses

    def body(self):
        self.pmod_trigger_sequence()
        self.tdds_offset_register.reset()
        self.start_stages()

        # STAGE 2: NUCLEAR SPIN INITIALIZATION (reduced swap), q1 then q2
        self.nuclear_spin_initialization("q1")
        self.nuclear_spin_initialization("q2")

        # MEASURE ZI, IZ OR ZZ, then the red spin readout (ARTIQ)
        self.tomography(self.cfg.tomography_setting)
        self.sync_all(self.cfg.pulse_seq_delay_treg)