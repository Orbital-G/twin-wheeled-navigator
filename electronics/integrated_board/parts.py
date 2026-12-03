"""統合基板 v0.7 (Pi 4) の部品とネット (回路図と基板の共通の元データ)
v0.7: 自分で線を作るコネクタを JST PH に (J4 顔パネル 6P, J9 UART 3P), 電源ボタン J12, キャリブレーション J13,
緊急停止 J14 (Q5 で MKS への電源だけ切る), U2 を在庫のある AP63301QWU-7 (ピンも外形も同じ) に"""

FP = dict(
    R0603="Resistor_SMD:R_0603_1608Metric", C0603="Capacitor_SMD:C_0603_1608Metric",
    C0805="Capacitor_SMD:C_0805_2012Metric", C1206="Capacitor_SMD:C_1206_3216Metric",
    R2512="Resistor_SMD:R_2512_6332Metric", SOD123="Diode_SMD:D_SOD-123", SMB="Diode_SMD:D_SMB",
    SOT23="Package_TO_SOT_SMD:SOT-23", SO8P="Package_SO:PowerPAK_SO-8_Single",
    LED="LED_SMD:LED_0603_1608Metric", F1206="Fuse:Fuse_1206_3216Metric",
    F2410="Fuse:Fuse_Littelfuse-NANO2-451_453", CP8="Capacitor_SMD:CP_Elec_8x10",
    SH3="Connector_JST:JST_SH_SM03B-SRSS-TB_1x03-1MP_P1.00mm_Horizontal",
    SH4="Connector_JST:JST_SH_SM04B-SRSS-TB_1x04-1MP_P1.00mm_Horizontal",
    SH8="Connector_JST:JST_SH_SM08B-SRSS-TB_1x08-1MP_P1.00mm_Horizontal",
    PH2="Connector_JST:JST_PH_B2B-PH-K_1x02_P2.00mm_Vertical", PH3="Connector_JST:JST_PH_B3B-PH-K_1x03_P2.00mm_Vertical",
    PH6="Connector_JST:JST_PH_B6B-PH-K_1x06_P2.00mm_Vertical", PH4="Connector_JST:JST_PH_B4B-PH-K_1x04_P2.00mm_Vertical",
    TERM="TerminalBlock_Phoenix:TerminalBlock_Phoenix_MKDS-1,5-2_1x02_P5.00mm_Horizontal",
    XT60="Connector_AMASS:AMASS_XT60PW-M_1x02_P7.20mm_Horizontal",
    PI="Connector_IDC:IDC-Header_2x20_P2.54mm_Vertical",
    TP="TestPoint:TestPoint_Pad_D1.5mm", HOLE="MountingHole:MountingHole_2.7mm_M2.5",
    QSOP16="Package_SO:QSOP-16_3.9x4.9mm_P0.635mm", MSOP10="Package_SO:VSSOP-10_3x3mm_P0.5mm",
    TSOT6="Package_TO_SOT_SMD:TSOT-23-6", SOT236="Package_TO_SOT_SMD:SOT-23-6",
    XTAL="Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm", L66="Inductor_SMD:L_Bourns_SRN6045TA",
    VH="Connector_JST:JST_VH_B2P-VH_1x02_P3.96mm_Vertical", CP85="Capacitor_SMD:CP_Elec_8x10.5",
    QFN28="Package_DFN_QFN:QFN-28-1EP_5x5mm_P0.5mm_EP3.35x3.35mm",
)


def P(ref, lib, val, fp, nets, block, **kw):
    d = dict(ref=ref, lib=lib, val=val, fp=FP.get(fp, fp), nets=nets, block=block)
    d.update(kw)
    return d


def R(ref, val, a, b, block, fp="R0603", **kw):
    return P(ref, "Device:R", val, fp, {"1": a, "2": b}, block, **kw)


def C(ref, val, a, b, block, fp="C0603", **kw):
    return P(ref, "Device:C", val, fp, {"1": a, "2": b}, block, **kw)


S = "S_COM"; G = "G_COM"
PARTS = [
    # ---------------------------------------------------------------- 1 電源の入口
    P("J1", "Connector_Generic:Conn_01x02", "XT60PW-M", "XT60", {"1": "GND", "2": "BAT+"}, 1,
      desc="バッテリ入力 (1 が -, 2 が +)", LCSC="C98732", asm="手"),
    P("Q1", "TWR:Q_PMOS_SO8", "DMP4015SPSQ", "SO8P", {"1": S, "2": S, "3": S, "4": G, "5": "BAT+"}, 1,
      desc="逆接保護", LCSC="C384564"),
    P("Q2", "TWR:Q_PMOS_SO8", "DMP4015SPSQ", "SO8P", {"1": S, "2": S, "3": S, "4": G, "5": "VSYS_RAW"}, 1,
      desc="電源スイッチ", LCSC="C384564"),
    R("R1", "100k", S, G, 1, LCSC="C25803"),
    P("D1", "Device:D_Zener", "BZT52C12", "SOD123", {"1": S, "2": G}, 1, desc="Vgs を 12 V に制限", LCSC="C19077410"),
    C("C1", "100n 50V", G, "VSYS_RAW", 1, desc="ソフトスタート", LCSC="C14663"),
    R("R2", "47k", G, "Q3_D", 1, LCSC="C25819"),
    P("Q3", "Transistor_FET:2N7002", "2N7002", "SOT23", {"1": "EN", "2": "GND", "3": "Q3_D"}, 1, LCSC="C8545"),
    # ---------------------------------------------------------------- 3 電流と電圧
    R("R3", "2m 1% 3W", "VSYS_RAW", "VSYS", 3, fp="R2512", desc="電流シャント LRS2512-3WR002F", LCSC="C481527"),
    P("U1", "Sensor_Energy:INA226", "INA226AIDGSR", "MSOP10",
      {"1": "GND", "2": "GND", "3": "INA_ALERT", "4": "SDA", "5": "SCL", "6": "3V3", "7": "GND",
       "8": "VSYS", "9": "VSYS", "10": "VSYS_RAW"}, 3, desc="I2C 0x40", LCSC="C49851"),
    C("C2", "100n", "3V3", "GND", 3, LCSC="C14663"),
    R("R4", "10k", "INA_ALERT", "3V3", 3, LCSC="C25804"),
    # ---------------------------------------------------------------- 4 保護と分配
    P("D2", "Device:D_Zener", "SMBJ24A", "SMB", {"1": "VSYS", "2": "GND"}, 4, desc="TVS (片方向)", LCSC="C19077578"),
    P("C3", "Device:C_Polarized", "220u 35V", "CP85", {"1": "VSYS", "2": "GND"}, 4, desc="GVT1V227M0810CNVC", LCSC="C2983323"),
    C("C4", "10u 50V", "VSYS", "GND", 4, fp="C1206", LCSC="C13585"),
    C("C5", "10u 50V", "VSYS", "GND", 4, fp="C1206", LCSC="C13585"),
    P("F1", "Device:Fuse", "10A 0451010.MRL", "F2410", {"1": "VMOT", "2": "VMOT_R"}, 4, LCSC="C44479"),
    P("F2", "Device:Fuse", "10A 0451010.MRL", "F2410", {"1": "VMOT", "2": "VMOT_L"}, 4, LCSC="C44479"),
    # ---------------------------------------------------------------- 6 緊急停止 (v0.7): MKS への電源だけ切る。Pi 4 は動いたまま
    # J14 に緊急停止の NC 接点。閉じている間 ESTOP_OK が 3.3 V → Q6 が入り Q5 のゲートを下げて VMOT へ通す。
    # 押す (NC が開く) か線が抜けると R22 で ESTOP_OK が 0 V → Q5 が切れる。回生は Q5 の中のダイオードで VSYS へ戻る
    # Pi は R23 (47k) ごしに読むだけ。Pi のピンが誤って出力 High やプルアップになっても ESTOP_OK は 0.6 V 以下で Q6 は入らない
    P("Q5", "TWR:Q_PMOS_SO8", "DMP4015SPSQ", "SO8P", {"1": "VSYS", "2": "VSYS", "3": "VSYS", "4": "G_MOT", "5": "VMOT"}, 6,
      desc="モータの電源スイッチ (緊急停止)", LCSC="C384564"),
    R("R20", "100k", "VSYS", "G_MOT", 6, desc="ふだんは切れている側へ", LCSC="C25803"),
    P("D9", "Device:D_Zener", "BZT52C12", "SOD123", {"1": "VSYS", "2": "G_MOT"}, 6, desc="Vgs を 12 V に制限 (D1 と同じ部品)", LCSC="C19077410"),
    C("C13", "100n 50V", "G_MOT", "VMOT", 6, desc="ソフトスタート (MKS の電解への突入を抑える)", LCSC="C14663"),
    R("R21", "47k", "G_MOT", "Q6_D", 6, LCSC="C25819"),
    P("Q6", "Transistor_FET:2N7002", "2N7002", "SOT23", {"1": "ESTOP_OK", "2": "GND", "3": "Q6_D"}, 6, LCSC="C8545"),
    R("R22", "10k", "ESTOP_OK", "GND", 6, desc="緊急停止が開くと 0 V (切れる側)。Pi のプルアップや誤った出力に負けない強さ", LCSC="C25804"),
    R("R23", "47k", "ESTOP_OK", "ESTOP_PI", 6, desc="Pi の GPIO26 で押されたかを読む。Pi から Q6 を入れられないよう大きめ", LCSC="C25819"),
    R("R24", "1k", "3V3", "ESTOP_SRC", 6, desc="線が GND に触れても 3.3 V を守る", LCSC="C21190"),
    P("J14", "Connector_Generic:Conn_01x02", "緊急停止 (NC) PH 2P", "PH2", {"1": "ESTOP_SRC", "2": "ESTOP_OK"}, 6,
      desc="JST B2B-PH-K-S。緊急停止を付けない時は 2 本を短絡したプラグを挿す (挿さないとモータに電源が行かない)"),
    P("F3", "Device:Fuse", "2A 0466002.NRHF", "F1206", {"1": "VSYS", "2": "VIN_5V"}, 4, LCSC="C3105"),
    P("J2", "Connector_Generic:Conn_01x02", "右脚 MKS 電源 VH 2P", "VH", {"1": "VMOT_R", "2": "GND"}, 4, desc="JST B2P-VH", LCSC="C160315", asm="手"),
    P("J3", "Connector_Generic:Conn_01x02", "左脚 MKS 電源 VH 2P", "VH", {"1": "VMOT_L", "2": "GND"}, 4, desc="JST B2P-VH", LCSC="C160315", asm="手"),
    # ---------------------------------------------------------------- 2 電源ボタン
    R("R5", "10k", S, "PBTN_HI", 2, LCSC="C25804"),
    P("D3", "Diode:1N4148W", "1N4148W", "SOD123", {"1": "BTN_D", "2": "BTN"}, 2, LCSC="C81598"),
    R("R6", "47k", "BTN_D", "EN", 2, LCSC="C25819"),
    P("D4", "Diode:1N4148W", "1N4148W", "SOD123", {"1": "HOLD_D", "2": "VSYS"}, 2, LCSC="C81598"),
    R("R7", "47k", "HOLD_D", "EN", 2, LCSC="C25819"),
    R("R8", "100k", "EN", "GND", 2, LCSC="C25803"),
    P("D5", "Device:D_Zener", "BZT52C12", "SOD123", {"1": "EN", "2": "GND"}, 2, desc="EN を 12 V に制限 (D1 と同じ部品)", LCSC="C19077410"),
    P("Q4", "Transistor_FET:2N7002", "2N7002", "SOT23", {"1": "KILL", "2": "GND", "3": "EN"}, 2, LCSC="C8545"),
    C("C6", "10u", "KILL", "GND", 2, fp="C0805", LCSC="C15850"),
    R("R9", "1M", "KILL", "GND", 2, LCSC="C22935"),
    R("R10", "2.2M", "BTN", "KILL", 2, LCSC="C22938"),
    R("R11", "1k", "PWR_KILL", "KILL_D", 2, LCSC="C21190"),
    P("D6", "Diode:1N4148W", "1N4148W", "SOD123", {"1": "KILL", "2": "KILL_D"}, 2, LCSC="C81598"),
    R("R12", "100k", "BTN", "PWR_BTN", 2, LCSC="C25803"),
    R("R13", "22k", "PWR_BTN", "GND", 2, LCSC="C31850"),
    C("C7", "100n", "PWR_BTN", "GND", 2, LCSC="C14663"),
    # ---------------------------------------------------------------- 5 5 V 電源
    C("C8", "10u 50V", "VIN_5V", "GND", 5, fp="C1206", LCSC="C13585"),
    C("C9", "10u 50V", "VIN_5V", "GND", 5, fp="C1206", LCSC="C13585"),
    R("R14", "100k", "VIN_5V", "EN5", 5, LCSC="C25803"),
    R("R15", "12k", "EN5", "GND", 5, desc="約 11.0 V で 5 V を止める", LCSC="C22790"),
    P("U2", "Regulator_Switching:AP63200WU", "AP63300WU-7", "TSOT6",
      {"1": "FB5", "2": "EN5", "3": "VIN_5V", "4": "GND", "5": "SW5", "6": "BST5"}, 5,
      desc="v0.7: AP63300WU-7 が DigiKey で入荷待ちのため, ピンも外形も同じ AP63301QWU-7 (軽い負荷でも PWM) に替えた"),
    C("C10", "100n", "BST5", "SW5", 5, LCSC="C14663"),
    P("L1", "Device:L", "6.8u SWPA6045S", "L66", {"1": "SW5", "2": "5V0"}, 5, desc="Sunlord SWPA6045S6R8MT Isat 4.3A", LCSC="C57254"),
    C("C11", "22u", "5V0", "GND", 5, fp="C0805", LCSC="C45783"),
    C("C12", "22u", "5V0", "GND", 5, fp="C0805", LCSC="C45783"),
    R("R16", "27k", "5V0", "FB5", 5, desc="出力 5.04 V (R17 と組で)", LCSC="C22967"),
    R("R17", "5.1k", "FB5", "GND", 5, LCSC="C23186"),
    R("R18", "1k", "5V0", "LED7_A", 5, LCSC="C21190"),
    P("D7", "Device:LED", "緑 5V", "LED", {"1": "GND", "2": "LED7_A"}, 5, LCSC="C2986059"),
    # ---------------------------------------------------------------- 7 コネクタ
    P("J4", "Connector_Generic:Conn_01x06", "顔パネル PH 6P", "PH6",
      {"1": "5V0", "2": "3V3", "3": "GND", "4": "SDA", "5": "SCL", "6": "FP_INT"}, 7,
      desc="JST B6B-PH-K-S。顔パネルの基板 (あとで設計) へ 5 V, 3.3 V, I2C, 割り込み"),
    P("J9", "Connector_Generic:Conn_01x03", "UART PH 3P", "PH3", {"1": "GND", "2": "TXD", "3": "RXD"}, 7, desc="JST B3B-PH-K-S。Pi のデバッグ UART"),
    P("J12", "Connector_Generic:Conn_01x02", "電源ボタン PH 2P", "PH2", {"1": "PBTN_HI", "2": "BTN"}, 2,
      desc="JST B2B-PH-K-S。後面の押しボタン (E-Switch PS1024) へ"),
    P("J13", "Connector_Generic:Conn_01x02", "キャリブレーション PH 2P", "PH2", {"1": "CAL_BTN", "2": "GND"}, 7,
      desc="JST B2B-PH-K-S。後面の押しボタンへ。押すと GPIO5 が 0 V (GPIO5 は起動直後から Pi の内部プルアップが入っている)"),
    R("R25", "1k", "CAL_BTN", "CAL", 7, desc="Pi の GPIO5 を守る", LCSC="C21190"),
    P("J11", "Connector_Generic:Conn_01x04", "IMU PH 4P", "PH4", {"1": "GND", "2": "3V3", "3": "SDA", "4": "SCL"}, 7,
      desc="JST B4B-PH-K-S (v0.7 で SH から PH に)。IMU (STEMMA QT) へは PH-SH の既製の線 (Adafruit 4424)。並びは Qwiic と同じ GND, 3.3 V, SDA, SCL"),
    P("TP1", "Connector:TestPoint", "GPIO18", "TP", {"1": "GPIO18"}, 7),
    P("TP2", "Connector:TestPoint", "IMU_INT", "TP", {"1": "IMU_INT"}, 7),
    R("R19", "1k", "STATUS", "LED8_A", 7, LCSC="C21190"),
    P("D8", "Device:LED", "青 STATUS", "LED", {"1": "GND", "2": "LED8_A"}, 7, LCSC="C2986058"),
]

# v0.7: Q1, Q2, Q5 (PowerDI5060-8, 裏に放熱パッド) と U1 (INA226, 0.5 mm ピッチ) は手はんだに向かないので JLC が付ける (拡張部品 2 種)
HAND = {
    "U2": "AP63301QWU-7",
    "L1": "Bourns SRN6045TA-6R8M", "F1": "Eaton TR1-2410FA10-R", "F2": "Eaton TR1-2410FA10-R",
    "F3": "Littelfuse 0466002.NR", "R3": "Bourns CRE2512-FZ-R002E-3", "J4": "JST B6B-PH-K-S",
    "J9": "JST B3B-PH-K-S", "J12": "JST B2B-PH-K-S", "J13": "JST B2B-PH-K-S", "J14": "JST B2B-PH-K-S", "J11": "JST B4B-PH-K-S", "J1": "Amass XT60PW-M", "J2": "JST B2P-VH", "J3": "JST B2P-VH", "J10": "On Shore 302-S401",
}
for _p in PARTS:
    if _p["ref"] in HAND:
        _p["asm"] = "手"; _p["mpn"] = HAND[_p["ref"]]
for _p in PARTS:
    if _p["ref"] == "L1": _p["val"] = "6.8u SRN6045TA"
    if _p["ref"] == "U2": _p["val"] = "AP63301QWU-7"
    if _p["ref"] in ("F1", "F2"): _p["val"] = "10A 2410"
    if _p["ref"] == "F3": _p["val"] = "2A 0466002"
    if _p["ref"] == "R3": _p["val"] = "2m 1% 3W"

PI_NETS = {1: "3V3", 2: "5V0", 3: "SDA", 4: "5V0", 5: "SCL", 6: "GND", 7: "PWR_BTN", 8: "TXD", 9: "GND",
           10: "RXD", 11: "PWR_KILL", 12: "GPIO18", 13: "INA_ALERT", 14: "GND", 15: "FP_INT", 16: "IMU_INT",
           17: "3V3", 18: "STATUS", 20: "GND", 25: "GND", 29: "CAL", 30: "GND", 34: "GND", 37: "ESTOP_PI", 39: "GND"}
PARTS.append(P("J10", "Connector_Generic:Conn_02x20_Odd_Even", "Pi 4 (40P リボン)", "PI",
               {str(i): PI_NETS.get(i) for i in range(1, 41)}, 8,
               desc="2x20 箱型ヘッダ。40 ピンのリボン線 (1 番どうし) で Pi 4 の GPIO へ。5 V は 2, 4 番で Pi 4 へ給電", asm="手", mpn="On Shore 302-S401"))

# 基板の座標 (u: 前向き, v: 左向き, 左下角が原点) の取付穴
HOLES = dict(MKS=[(3.29, 3.28), (65.21, 3.28), (3.29, 51.47), (65.21, 51.47)],
             IMU=[(21.54, 19.24), (41.86, 19.24), (21.54, 31.96), (41.86, 31.96)])
for k, lst in HOLES.items():
    for i, uv in enumerate(lst):
        PARTS.append(P(f"H{len([p for p in PARTS if p['ref'].startswith('H')]) + 1}", "Mechanical:MountingHole",
                       f"M2.5 {k}", "HOLE", {}, 9, uv=uv))

PWR_FLAGS = ["GND", "3V3", "5V0", "VIN_5V"]

BLOCKS = {1: "1 電源の入口 (逆接保護と電源スイッチ)", 2: "2 電源ボタン (ソフトラッチ)", 3: "3 電流と電圧 (INA226)",
          4: "4 保護と分配", 5: "5 5 V 電源 (AP63301Q)", 6: "6 緊急停止 (モータの電源)", 7: "7 コネクタ",
          8: "8 Raspberry Pi 4 (40P リボン線)", 9: "取付穴"}
