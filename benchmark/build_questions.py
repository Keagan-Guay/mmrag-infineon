"""Generates benchmark/questions.json from the list below.

Each answerable question was drafted by an AI assistant from the extracted text of the cited page of the PDF listed in sources.json,
gold = (doc id, 1-based PDF page). Split is BY DOCUMENT: 'tune' documents are used for choosing
weights / thresholds; 'heldout' documents are only used for reporting.
Unanswerable questions have no gold page; their key terms were searched for by hand in the text layer
of the indexed pages when they were written.
"""
import json, sys
from pathlib import Path

T, H = "tune", "heldout"
# (doc, page, qtype, question)
ANS = [
 # ---------------- tuning documents ----------------
 ("1ed21x7x", 7, "text", "What three types of short circuit can occur in a typical motor drive application according to the 1ED21x7x application note?"),
 ("1ed21x7x", 5, "table", "What are the typical turn-on and turn-off propagation delays of the 1ED21x7x compared with IR2127 and IRS2127?"),
 ("1ed21x7x", 5, "table", "What peak output current can the 1ED21x7x drive at turn-on and turn-off?"),
 ("1ed21x7x", 12, "table", "In the de-sat design example with a 60 A over-current threshold and 40 mohm RDSon, what VDS of the power switch is used in slow mode and fast mode?"),
 ("1ed21x7x", 15, "figure", "Which figure shows the negative VS transient safe operating area of the 1ED21x7x at VCC = VBS = 15 V?"),
 ("1ed21x7x", 17, "text", "What pulse widths was the 1ED21x7x tested with for VCC and VBS surge voltages?"),
 ("coolsic_an2025_10", 9, "text", "What are the two maximum virtual junction temperatures given for the CoolSiC MOSFET 1200 V G2 and for how long may the overload value be used?"),
 ("coolsic_an2025_10", 17, "text", "Why can Eoss and Qoss of a SiC MOSFET not be calculated simply as one half Coss times VDS squared?"),
 ("coolsic_an2025_10", 20, "figure", "Which figure defines gate charge QG, QGS(pl) and QGD with the imaginary plateau for the SiC MOSFET?"),
 ("coolsic_an2025_10", 24, "text", "Which five parameters determine the safe operating area of a CoolSiC MOSFET?"),
 ("coolsic_an2025_10", 28, "text", "How should the minimum dead time of a SiC MOSFET half-bridge be confirmed in a real system?"),
 ("gate_drive_mosfets", 9, "text", "How are CISS, COSS and CRSS derived from CGS, CGD and CDS for a power MOSFET?"),
 ("gate_drive_mosfets", 17, "text", "In the 100 kHz switcher example with 16 nC gate charge and 100 ns switching time, what gate current and gate resistor are estimated?"),
 ("gate_drive_mosfets", 22, "text", "What are truly differential inputs on the 1EDN7550 and 1EDN8550 gate drivers and why do they prevent false triggering?"),
 ("gate_drive_mosfets", 26, "text", "How do silicon-on-insulator half-bridge gate drivers avoid latch-up and what bootstrap diode resistance do they feature?"),
 ("gate_drive_mosfets", 6, "text", "What rating is suggested for a Zener diode connected between gate and source to clamp VGS?"),
 ("ipdq60r016cm8", 3, "table", "What are the maximum pulsed drain current and single-pulse avalanche energy of the IPDQ60R016CM8?"),
 ("ipdq60r016cm8", 5, "table", "What is the typical and maximum drain-source on-state resistance of the IPDQ60R016CM8 at 25 degrees C and at 150 degrees C?"),
 ("ipdq60r016cm8", 5, "table", "What is the gate threshold voltage range and the input capacitance of the IPDQ60R016CM8?"),
 ("ipdq60r016cm8", 8, "figure", "Show the typical output characteristics plot ID versus VDS at Tj = 25 degrees C with VGS as parameter for the IPDQ60R016CM8."),
 ("ipdq60r016cm8", 14, "text", "Which revision of the IPDQ60R016CM8 datasheet updated RthJC and on what date?"),
 ("ipdq60r016cm8", 1, "text", "Which package does the IPDQ60R016CM8 use and which pin is the driver source?"),
 ("xmc4700_datasheet", 5, "text", "How many MultiCAN nodes and message objects does the XMC4700 have and what is the maximum CAN data rate?"),
 ("xmc4700_datasheet", 6, "text", "In the XMC4 ordering code, which letter denotes the temperature range of -40 to 125 degrees C?"),
 ("xmc4700_datasheet", 10, "table", "What is the SCU_IDCHIP identification register value of XMC4800 devices?"),
 ("xmc4700_datasheet", 4, "figure", "Which figure shows the system block diagram of the XMC4700/XMC4800 with CPU, bus matrix, memories and peripherals?"),
 ("xmc4700_datasheet", 8, "table", "How many ADC channels does the XMC4700-F100x2048 derivative have?"),
 ("pfc_ccm_boost_design_guide", 3, "text", "In critical conduction mode PFC how large is the inductor current ripple compared with the average current?"),
 ("pfc_ccm_boost_design_guide", 8, "text", "Which MOSFET characteristics matter for a CCM boost PFC and does body diode reverse recovery matter?"),
 ("pfc_ccm_boost_design_guide", 12, "table", "In the PFC design example with 1200 W output and 85 V minimum line, what are the switch RMS current and conduction loss?"),
 ("pfc_ccm_boost_design_guide", 17, "text", "What input voltage range and efficiency does the ICE3PCS01G PFC controller support?"),
 ("pfc_ccm_boost_design_guide", 23, "figure", "Where is the schematic of the evaluation board for the PFC boost converter design guide?"),
 ("optimos_datasheet_explanation", 12, "table", "What is the maximum thermal resistance junction to case RthJC in the OptiMOS datasheet explanation example?"),
 ("optimos_datasheet_explanation", 20, "figure", "Which figure shows the OptiMOS capacitances Ciss Coss Crss as a function of VDS at VGS = 0 V and 1 MHz?"),
 ("optimos_datasheet_explanation", 5, "text", "Which datasheet is used as the example in the OptiMOS power MOSFET datasheet explanation?"),
 ("optimos_datasheet_explanation", 8, "figure", "Show the diagram of drain current ID versus case temperature for VGS of at least 10 V in the OptiMOS datasheet explanation."),
 # ---------------- held-out documents ----------------
 ("coolsic_m2_easy", 7, "text", "What dynamic gate-source voltage peaks are allowed for CoolSiC MOSFET M2 and for what duty cycle?"),
 ("coolsic_m2_easy", 12, "text", "How much higher is the gate charge QG of the CoolSiC M2 than the M1H at VGS(on) = 18 V?"),
 ("coolsic_m2_easy", 13, "text", "Which phenomena define the constant failure rate region of the bathtub curve for SiC MOSFETs?"),
 ("coolsic_m2_easy", 16, "figure", "Which figure shows the influence of dead time duration on switching losses of the M2 at Tvj = 175 degrees C?"),
 ("coolsic_m2_easy", 10, "figure", "Show the typical on-resistance versus junction temperature comparison of 1200 V M1H and M2 .XT."),
 ("imta65r020m2h", 3, "table", "What is the continuous DC drain current of the IMTA65R020M2H at 25 and 100 degrees C?"),
 ("imta65r020m2h", 5, "table", "What turn-on and turn-off gate voltages are recommended for the IMTA65R020M2H?"),
 ("imta65r020m2h", 1, "table", "What are the key performance parameters of the 650 V CoolSiC G2 IMTA65R020M2H such as RDS(on) and QG?"),
 ("imta65r020m2h", 17, "text", "What changed in revision 2.1 of the IMTA65R020M2H datasheet?"),
 ("imta65r020m2h", 8, "table", "What is the MOSFET forward recovery charge of the IMTA65R020M2H at dI/dt of 1000 A per microsecond?"),
 ("ipt012n08n5", 1, "table", "Which package does the IPT012N08N5 use and what are its on-resistance and current ratings?"),
 ("ipt012n08n5", 3, "table", "What are the pulsed drain current and single-pulse avalanche energy of the IPT012N08N5?"),
 ("ipt012n08n5", 5, "table", "What is the gate threshold voltage range of the OptiMOS 5 80 V IPT012N08N5?"),
 ("ipt012n08n5", 8, "figure", "Show the typical output and transfer characteristics diagrams of the IPT012N08N5."),
 ("ipcei_coolsic_workshop", 4, "text", "In which years did Infineon release its first commercial SiC Schottky diodes and SiC MOSFETs?"),
 ("ipcei_coolsic_workshop", 9, "text", "What short-circuit rating and overload junction temperature are claimed for the CoolSiC 1200 V G2 technology?"),
 ("ipcei_coolsic_workshop", 7, "figure", "Which slide compares normalized RDSon versus junction temperature of CoolSiC trench against planar SiC MOSFET competitors?"),
 ("ipcei_coolsic_workshop", 16, "figure", "In the half-bridge solar inverter test how much does shortening the dead time from 500 ns to 100 ns improve efficiency and temperature?"),
 ("ipcei_coolsic_workshop", 20, "figure", "Show the forward-mode efficiency versus output power curves of the 800 V to 550 V 680 V and 800 V CLLC tests for G1 and G2 devices."),
 ("ipcei_coolsic_workshop", 24, "text", "What on-resistance does the CoolSiC JFET 1200 V G1 in Q-DPAK of the SSCB reference design achieve?"),
 ("monolithic_hv_gate_drivers", 6, "table", "In the bootstrap capacitor sizing example with VCC of 15 V, what voltage drop and capacitor value result?"),
 ("monolithic_hv_gate_drivers", 10, "table", "What gate-on resistor values are chosen for the IRGP30B120K and IRG4PH30K to obtain 5 V/ns dVout/dt?"),
 ("monolithic_hv_gate_drivers", 15, "text", "What event makes the VS node go below ground in a half-bridge gate driver and what is the steady-state clamp level?"),
 ("monolithic_hv_gate_drivers", 20, "text", "Where should the ground plane not be placed in the PCB layout of a high-voltage gate driver?"),
 ("pfc_800w_to247_4pin", 5, "table", "What are the specifications of the 800 W PFC boost design example: input range, output voltage, switching frequency and ripple?"),
 ("pfc_800w_to247_4pin", 9, "figure", "Which figure shows the simplified MOSFET turn-on and turn-off waveform with gate charge regions in the TO-247 4pin PFC note?"),
 ("pfc_800w_to247_4pin", 14, "figure", "Show the detailed schematic of the TO-247 4pin driving circuit with a non-isolated driver."),
 ("pfc_800w_to247_4pin", 24, "text", "Why must the current measurement loop be kept small when measuring switching waveforms?"),
 ("pfc_800w_to247_4pin", 1, "text", "How many PCB layers does the 800 W PFC reference design with the 600 V CoolMOS C7 TO-247 4pin use?"),
 ("toll_c7_gold_600v", 5, "text", "What is the lowest RDS(on) of the 600 V CoolMOS C7 Gold in TOLL and what range will be available?"),
 ("toll_c7_gold_600v", 5, "figure", "Show the gate charge comparison for 102 mohm and 125 mohm devices."),
 ("toll_c7_gold_600v", 18, "text", "Which moisture sensitivity level does the G7 technology in TOLL support?"),
 ("toll_c7_gold_600v", 26, "text", "Which via layout of the TOLL daughter board is made for best thermal performance?"),
 ("toll_c7_gold_600v", 10, "text", "Why are only Eoss losses considered in the capacitive switching loss chart for hard switching with TOLL?"),
]
UNANS = [
 (T, "What is the unit price of the IPDQ60R016CM8 when ordering 1000 pieces?"),
 (T, "What is the mean time between failures of the XMC4700 in hours?"),
 (T, "What is the typical delivery lead time for the 1ED21x7x gate driver?"),
 (T, "Which Infineon IGBT module is recommended for a 3.3 kV railway traction inverter?"),
 (T, "What is the Bluetooth radio range of the XMC4800?"),
 (T, "How many CoolMOS CM8 devices were shipped in 2023?"),
 (H, "What is the warranty period for the IPT012N08N5?"),
 (H, "How many employees does Infineon have worldwide?"),
 (H, "Which customers have adopted the CoolSiC 650 V G2 MOSFET in production?"),
 (H, "What is the recommended Python library to control the CoolSiC gate driver evaluation board?"),
 (H, "What is the price comparison between CoolSiC MOSFETs and GaN HEMTs per ampere?"),
 (H, "Which standard governs the acoustic noise level of the 800 W PFC converter fan?"),
]
SPLIT_DOCS = {"1ed21x7x","coolsic_an2025_10","gate_drive_mosfets","ipdq60r016cm8","xmc4700_datasheet","pfc_ccm_boost_design_guide","optimos_datasheet_explanation"}

def build():
    qs = []
    for doc, page, qt, q in ANS:
        qs.append({"id": f"q{len(qs)+1:03d}", "split": T if doc in SPLIT_DOCS else H, "qtype": qt,
                   "question": q, "gold": [{"doc": doc, "page": page}]})
    for sp, q in UNANS:
        qs.append({"id": f"q{len(qs)+1:03d}", "split": sp, "qtype": "unanswerable", "question": q, "gold": []})
    out = {"note": "Drafted by an AI assistant from the cited pages; not independently checked. Split is by document. gold = 1-based PDF page of the page in sources.json that answers the question.",
           "questions": qs}
    Path(__file__).with_name("questions.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(len(qs), Counter((q["split"], q["qtype"]) for q in qs))

if __name__ == "__main__":
    build()
