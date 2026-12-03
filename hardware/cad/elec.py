"""胴体の中の電装 (v0.8)。形は胴体座標 R (x 前, y 左, z 上) で作り, 最後に z 軸まわり 180 度回して F に渡す。

実物の資料から取った寸法
- MKS ESP32 FOC V1.0 (makerbase-motor/MKS-ESP32FOC, MKS-ESP32-FOC-V1.0 ブランチの基板 PDF と取扱説明書)
    基板 68.5 x 54.76 x 1.6, 角 R2.8, 取付穴 φ3.0 x4 (基板の左下角から (3.29, 3.28) (65.21, 3.28) (3.29, 51.47) (65.21, 51.47))
    部品の最大高さ: 上面側は基板下面から 12.5 (USB-B), 下面側は 3.4 (XH のピン)
    端子 (上面図, 左下角が原点): J3 電源 x 19.3..24.3 y 4.1 / USB-B x 32.1..44.2 (下の長辺)
                                J4, J5 モータ x 9.0..34.6 y 51.0 (上の長辺) / J1, J2 エンコーダ XH 縦型 x 65.9 y 12.3..42.8 (右の短辺)
- Raspberry Pi 4 Model B (v0.8 で Pi Zero 2W から替えた): 85 x 56 x 1.4, 角 R3, 取付穴 M2.5 (φ2.7) を左と上下の辺から 3.5 (穴の間隔 58 x 49)
    40 ピンは上の長辺 (穴の中心から 29 の所が中央, 列は下の辺から 51.27 と 53.81), USB と LAN は右の短辺:
    USB 2.0 x2 (中心は下の辺から 9.0), USB 3.0 x2 (27.0), LAN (45.75)。USB は高さ 16, LAN は 13.5, 右の辺から約 2 出る
- 統合基板 v0.7 (KiCad): 部品の位置は twr_ib.kicad_pcb のコートヤードから, 高さは部品の資料から
- v0.10: 前面パネルのスイッチをやめ, 後壁に押しボタン 2 つ (E-Switch PS1024ABLK, 穴 φ7.2), 蓋に緊急停止 (手持ち, ねじ φ16)
高さは最大高さのブロックで近似する (取付穴のまわりだけ空ける)。
"""
import numpy as np
import cadquery as cq

# ---------------- 寸法 ----------------
MKS_W, MKS_H, PCB_T, MKS_R = 68.5, 54.76, 1.6, 2.8
MKS_HOLES_B = [(3.29, 3.28), (65.21, 3.28), (3.29, 51.47), (65.21, 51.47)]       # 基板の左下角から
MKS_TOP, MKS_BOT = 12.5, 3.4                                                       # 基板下面からの最大高さ, 下面側の突き出し
MKS_CONN = {                                                                       # 端子の範囲 (基板の左下角から), 高さ (基板下面から)
    "motor": ((6.8, 37.1), (46.8, MKS_H), 11.6),        # J4 (モータ0), J5 (モータ1) ネジ端子 5.0 mm ピッチ, 電線は +y の辺から
    "power": ((16.8, 26.8), (0.0, 7.9), 11.6),          # J3 電源 (VIN 12-24 V), 電線は -y の辺から
    "usb": ((32.1, 44.2), (0.0, 16.3), 12.5),           # USB-B (CH340 経由で ESP32 の UART0)
    "enc": ((62.3, 68.1), (10.1, 45.0), 8.6),           # J1, J2 XH 6 ピン縦型 (上から挿す)
}
# Raspberry Pi 4 (Pi の左下角から a: 長辺方向, b: 短辺方向。a = 85 の辺に USB と LAN, b = 56 の辺に 40 ピン)
PI_W, PI_H, PI_T, PI_R = 85.0, 56.0, 1.4, 3.0
PI_HOLES_B = [(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)]
PI_LOW = 3.0                                            # 背の低い部品 (SoC, RAM など) の最大高さ (基板上面から)
PI_SD = dict(a=(-2.5, 12.5), b=(22.5, 33.5))            # microSD (裏, 後ろの辺から 2.5 出る)
PI_BOT = 1.5                                            # 裏の部品と microSD
PI_PORTS = dict(usb2=dict(a=(69.9, 87.1), b=(1.75, 16.25), h=16.0), usb3=dict(a=(69.9, 87.1), b=(19.75, 34.25), h=16.0),
                lan=dict(a=(66.5, 87.0), b=(37.75, 53.75), h=13.5))
PI_HDR = dict(a=(4.6, 60.4), b=(49.1, 56.0))            # 40 ピンのオスヘッダ + 挿したリボン線のソケット
PI_SOCK_H = 11.5                                        # ソケットの上面 (基板上面から)
PI_HS = dict(a=(22.0, 37.0), b=(24.5, 39.5), h=10.0)    # SoC のヒートシンク (付ける場合, 15 x 15 x 8 + SoC)
USB_LO, USB_HI = 4.0, 12.0                              # 下と上の USB の穴の中心 (基板上面から)

# ---------------- 配置 (胴体座標 R) ----------------
STACK_X0 = -10.5                                        # 積層の後ろの端 (アクチュエータの φ66 の前面 -17.2 から 6.7 mm)
STACK_C = np.array([STACK_X0 + MKS_W / 2, 0.0])         # 積層の中心 (x, y)
SPACER = (20.0, 20.0)                                   # MKS0-MKS1, MKS1-電源基板 の M2.5 スペーサ (XH を上から挿すすきま)
# v0.9: Pi 4 の棚は側壁の受け 4 つに留める (v0.8 の 30 mm スペーサはやめた)。棚を上げて Pi 4 を後ろへ寄せ,
#       バッテリを前へ寄せて, バッテリが上から抜ける通り道を空けた
SHELF_Z0 = 27.0                                         # 棚の下面 (側壁の受けの上面)
SHELF_T, PI_BOSS = 3.0, 2.0                             # 棚の板厚, Pi を載せるボスの高さ (M2.5 インサート)
Z_MKS0 = -56.0                                          # 下段 MKS の基板下面 (床 -61.5 から支柱 5.5)
Z_MKS1 = Z_MKS0 + PCB_T + SPACER[0]
Z_PWR = Z_MKS1 + PCB_T + SPACER[1]
Z_SHELF = SHELF_Z0                                      # 棚の下面
Z_PI = Z_SHELF + SHELF_T + PI_BOSS                      # Pi 4 の基板下面
PI_X0, PI_Y0 = -18.5, -35.0                             # Pi 4 の左下角 (胴体座標)。USB と LAN が前 (+x), 40 ピンが左 (+y)
# 棚の外形, リボン線とソケットを通す穴 (x 方向の長さ 59, 幅 8.5), 側壁へ伸ばす腕 (x の範囲) と受けのねじの位置 (|y|)
SHELF = dict(x=(-18.5, 66.0), y=(-37.5, 34.0), slot_x=(-15.5, 43.5), slot_y=(21.5, 30.0),
             arm_x=[(4.0, 12.0), (56.0, 64.0)], arm_w_end=51.5, screw_y=48.2)
# 側壁の受け (箱と一体, 下は 45 度で印刷のサポート不要): (名前, x の範囲, 上面の z, 壁からの出, ねじの |y|)
CORBEL = [("shelf", SHELF["arm_x"][0], SHELF_Z0, 8.5, SHELF["screw_y"]), ("shelf", SHELF["arm_x"][1], SHELF_Z0, 8.5, SHELF["screw_y"])]
# v0.9: 統合基板の押さえ (3D プリント x4): 統合基板の 4 隅の穴から側壁の受けへ。M2.5 x 10 で押さえ越しに 20 mm スペーサへ締める
IBB = dict(w=6.0, t=4.0, y_in=20.6, y_out=50.0, screw_y=46.0, corbel_out=12.5)
Y_WALL = 52.5                                           # 箱の側壁の内面 (|y|)
PWR_TOP, PWR_BOT = 3.0, 2.5                             # 統合基板: 背の低い SMD の範囲 (上 3.0) と THT のピンの突き出し (下 2.5)
# 統合基板 v0.6 (KiCad) の背の高い部品。座標は基板の左下角から (u: 前 +x, v: 左 +y), 高さは基板上面から
IB = dict(
    xt60=dict(u=(17.9, 34.1), v=(-2.2, 15.6), h=8.3),        # J1 XT60PW-M (横向き, 右の側面へ差す)
    vh_L=dict(u=(7.6, 15.6), v=(0.8, 9.4), h=16.5),          # J3 JST VH 2P 縦型 + ハウジング (嵌合の高さ 約 16.5): 左脚 MKS (中段) へ
    vh_R=dict(u=(42.4, 51.0), v=(45.9, 53.9), h=16.5),       # J2 同じ: 右脚 MKS (下段) へ
    cap=dict(u=55.85, v=5.0, d=8.0, h=10.5),                 # C3 220 uF 35 V 電解 (8 x 10.5)
    ind=dict(u=(9.0, 15.0), v=(24.4, 30.4), h=4.5),          # L1 5 V 降圧のコイル 6 x 6
    imu=dict(u=(18.9, 44.5), v=(16.7, 34.5), z=(3.0, 7.6)),  # Qwiic の IMU モジュール 25.6 x 17.8 (スペーサ 3)
    j10=dict(u=(5.02, 63.48), v=(35.97, 44.87), h=9.0,       # J10 2x20 箱型ヘッダ (On Shore 302-S401)
             sock_u=(6.4, 62.1), sock_v=(36.9, 43.9), sock_h=13.0),   # 挿したリボン線のソケット
)
# v0.10 (統合基板 v0.7): JST PH 縦型 (コートヤードの範囲)。高さはハウジングを挿した状態 (約 10.5, 線は上へ出る)
IB_PH = dict(J4_PH6=((63.43, 68.98), (13.73, 28.68)), J9_PH3=((7.82, 16.77), (50.03, 55.58)), J11_PH4=((45.08, 56.03), (29.77, 35.32)),
             J12_PH2=((0.23, 5.78), (27.33, 34.28)), J13_PH2=((0.23, 5.78), (19.93, 26.88)), J14_PH2=((64.18, 69.73), (36.33, 43.28)))
IB_PH_H = 10.5
BATT = dict(x=(70.0, 97.0), y=(-17.0, 17.0), z=(-60.0, 12.0))      # 4S 72x34x27 縦置き。v0.9: 7.5 mm 前へ (上から抜く通り道を Pi 4 の前に空けた)
DIVIDER = dict(x=(67.0, 69.0), y=(-20.0, 20.0), z_top=-35.0)
# 前面パネル: 基板は前壁の内側に平行, マトリクス LED は前壁の窓から外面とツライチ
FP = dict(pcb_x=(102.4, 104.0), y=(-38.0, 38.0), z=(-20.0, 36.0), back_x=99.0,
          led=dict(y=(-16.0, 16.0), z=(2.0, 34.0), x=(104.0, 112.0)),               # 8x8 マトリクス LED 32x32 (例: 1088AS)
          # v0.10: タクトスイッチと電源ボタンは前面パネルから外した (後壁の押しボタンへ)。顔パネルはあとで設計するので基板は仮の形
          boss=[(sy * 34.5, z) for sy in (-1, 1) for z in (-16.5, 32.5)])           # 前壁から出す M2.5 インサートのボス


# v0.10: スイッチ。後壁 (R 座標で x -90..-87.5) の下の帯に押しボタン 2 つ, 蓋 (z 54..56.5) に緊急停止
X_REAR_OUT, X_REAR_IN = -90.0, -87.5
# E-Switch PS1024ABLK: 穴 φ7.2 (FDM の縮みを見て φ7.4 で描く), M7 のねじ, 外へ出る押し棒 約 8.6。中の胴とはんだ端子は約 φ10 x 21 (目安)
# 箱から出したガード (外径 18, 内径 14, 高さ 9) で囲い, 転んで後ろの面が床に当たっても押されにくくする
REAR_BTN = dict(z=-40.0, ys=[(12.0, "SW_power_button"), (-12.0, "SW_cal_button")], hole_d=7.4, cap_d=6.0, cap_h=8.6,
                nut_d=10.0, nut_t=2.0, body_d=10.0, body_L=21.0, guard_in=14.0, guard_out=18.0, guard_h=9.0)
# 緊急停止 (手持ち, ねじ φ15.6): 蓋の穴 φ16.4 (印刷の縮み込みで φ16.2 相当)。蓋は 2.5 なので穴のまわりの下側に厚み 1.5 の輪を足して 4.0 で挟む。
# 頭と胴は形が分からないので仮の形 (頭 φ30 x 22, 付属のナット φ22 x 4, 胴 φ24)。蓋の下に使えるのは輪の下面から 34.5 (z 18 まで)
ESTOP = dict(x=84.0, y=34.0, hole_d=16.4, ring_r=15.0, ring_t=1.5, head_d=30.0, head_h=22.0, bezel_d=22.0, bezel_h=6.0,
             nut_d=22.0, nut_h=4.0, body_d=24.0, z_bottom=18.0, z_lid=54.0, lid_t=2.5)


def _rrect(w, h, r, z0, t, cx=0.0, cy=0.0):
    return cq.Workplane("XY").workplane(offset=z0).center(cx, cy).rect(w, h).extrude(t).edges("|Z").fillet(r)


def _cyl(x, y, r, z0, z1):
    return cq.Workplane("XY").workplane(offset=z0).center(x, y).circle(r).extrude(z1 - z0)


def _box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0).translate(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))


def _hex(x, y, af, z0, z1, bore=1.25):
    s = cq.Workplane("XY").workplane(offset=z0).center(x, y).polygon(6, af / np.cos(np.pi / 6)).extrude(z1 - z0)
    return s.cut(_cyl(x, y, bore, z0, z1))


def board_xy(pb, rot, W, H, c=STACK_C):
    """基板の左下角からの座標 -> 胴体座標 (rot: 0 か 180 度, 基板の中心が c)"""
    p = np.array(pb, float) - np.array([W / 2, H / 2])
    if rot == 180: p = -p
    return c + p


def mks_hole_xy():
    return [board_xy(h, 0, MKS_W, MKS_H) for h in MKS_HOLES_B]          # 穴の並びは 180 度回しても同じ


def mks_board(k, zb, rot):
    """MKS 1 枚: 本体 (基板 + 最大高さのブロック) と端子ブロック"""
    c = STACK_C
    pcb = _rrect(MKS_W, MKS_H, MKS_R, zb, PCB_T, *c)
    top = _rrect(MKS_W, MKS_H, MKS_R, zb + PCB_T, MKS_TOP - PCB_T, *c)
    bot = _rrect(MKS_W, MKS_H, MKS_R, zb - MKS_BOT, MKS_BOT, *c)
    conns = []
    for nm, ((x0, x1), (y0, y1), h) in MKS_CONN.items():
        p0, p1 = board_xy((x0, y0), rot, MKS_W, MKS_H), board_xy((x1, y1), rot, MKS_W, MKS_H)
        lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
        blk = _box(lo[0], hi[0], lo[1], hi[1], zb + PCB_T, zb + h)
        top = top.cut(_box(lo[0], hi[0], lo[1], hi[1], zb + PCB_T, zb + MKS_TOP + 1))
        conns.append((f"conn_{nm}_MKS{k}", blk, f"conn_{nm}"))
    for (x, y) in mks_hole_xy():
        pcb = pcb.cut(_cyl(x, y, 1.5, zb - 1, zb + PCB_T + 1))
        top = top.cut(_cyl(x, y, 3.3, zb, zb + MKS_TOP + 1))
        bot = bot.cut(_cyl(x, y, 3.3, zb - MKS_BOT - 1, zb + 1))
    body = pcb.union(top).union(bot)
    return [(f"MKS_ESP32_FOC_{k}", body, "mks")] + conns


def pi_ab(a, b):
    """Pi 4 の左下角からの座標 (a, b) -> 胴体座標 (x, y)"""
    return np.array([PI_X0 + a, PI_Y0 + b])


def pi_xy():
    return [pi_ab(*h) for h in PI_HOLES_B]


def pwr_board():
    """統合基板 (v0.6): MKS と同じ外形と取付穴で積層の3段目。上面は背の低い SMD の範囲だけ (背の高い部品は ib_parts)"""
    c = STACK_C; zb = Z_PWR
    pcb = _rrect(MKS_W, MKS_H, MKS_R, zb, PCB_T, *c)
    top = _rrect(MKS_W, MKS_H, MKS_R, zb + PCB_T, PWR_TOP, *c)
    bot = _rrect(MKS_W, MKS_H, MKS_R, zb - PWR_BOT, PWR_BOT, *c)
    for (x, y) in mks_hole_xy():
        pcb = pcb.cut(_cyl(x, y, 1.5, zb - 1, zb + PCB_T + 1))
        top = top.cut(_cyl(x, y, 3.3, zb, zb + PCB_T + PWR_TOP + 1)); bot = bot.cut(_cyl(x, y, 3.3, zb - PWR_BOT - 1, zb + 1))
    for k in ("xt60", "vh_L", "vh_R", "ind", "j10"):
        a, b = ib_box_xy(k)
        top = top.cut(_box(a[0], b[0], a[1], b[1], zb + PCB_T, zb + PCB_T + PWR_TOP + 1))
    for x, sg in ib_bracket_xy():          # v0.9: 押さえの下は部品なし (KiCad v0.6 で確認, C3 とは 0.2 mm)
        top = top.cut(_box(x - IBB["w"] / 2, x + IBB["w"] / 2, *sorted([sg * IBB["y_in"], sg * (MKS_H / 2 + 1)]), zb + PCB_T, zb + PCB_T + PWR_TOP + 1))
    return pcb.union(top).union(bot)


def ib_box_xy(k, ku="u", kv="v"):
    d = IB[k]
    return board_xy((d[ku][0], d[kv][0]), 0, MKS_W, MKS_H), board_xy((d[ku][1], d[kv][1]), 0, MKS_W, MKS_H)


def ib_parts():
    """統合基板の背の高い部品 (最大高さのブロック)"""
    zt = Z_PWR + PCB_T
    out = []
    for k, nm, mat in (("xt60", "IB_XT60", "ib_xt60"), ("vh_L", "IB_J3_VH_L", "ib_vh"), ("vh_R", "IB_J2_VH_R", "ib_vh"),
                       ("ind", "IB_inductor", "ib_ind")):
        a, b = ib_box_xy(k)
        out.append((nm, _box(a[0], b[0], a[1], b[1], zt, zt + IB[k]["h"]), mat))
    c = IB["cap"]; p = board_xy((c["u"], c["v"]), 0, MKS_W, MKS_H)
    out.append(("IB_cap_220u", _cyl(p[0], p[1], c["d"] / 2, zt, zt + c["h"]), "ib_cap"))
    m = IB["imu"]; a = board_xy((m["u"][0], m["v"][0]), 0, MKS_W, MKS_H); b = board_xy((m["u"][1], m["v"][1]), 0, MKS_W, MKS_H)
    imu = _box(a[0], b[0], a[1], b[1], zt + m["z"][0], zt + m["z"][0] + 1.6)
    imu = imu.union(_box(a[0], a[0] + 6.0, a[1] + 4.0, b[1] - 4.0, zt + m["z"][0] + 1.6, zt + m["z"][1]))      # Qwiic コネクタ (両端)
    imu = imu.union(_box(b[0] - 6.0, b[0], a[1] + 4.0, b[1] - 4.0, zt + m["z"][0] + 1.6, zt + m["z"][1]))
    cx, cy = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            imu = imu.union(_cyl(cx + sx * 10.16, cy + sy * 6.36, 2.0, zt, zt + m["z"][0]))                     # M2.5 スペーサ 3
    out.append(("IB_IMU_qwiic", imu, "ib_imu"))
    j = IB["j10"]; a, b = ib_box_xy("j10"); sa, sb = ib_box_xy("j10", "sock_u", "sock_v")
    hdr = _box(a[0], b[0], a[1], b[1], zt, zt + j["h"]).union(_box(sa[0], sb[0], sa[1], sb[1], zt + 3.0, zt + j["sock_h"]))
    out.append(("IB_J10_IDC_2x20", hdr, "ib_idc"))
    for nm, (u, v) in IB_PH.items():                                                       # v0.10: PH 縦型
        a = board_xy((u[0], v[0]), 0, MKS_W, MKS_H); b = board_xy((u[1], v[1]), 0, MKS_W, MKS_H)
        out.append((f"IB_{nm}", _box(min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1]), zt, zt + IB_PH_H), "ib_ph"))
    return out


def pi4():
    """Raspberry Pi 4: 基板 + 背の低い部品 + USB, LAN の箱。40 ピン (ソケット込み) とヒートシンクは別の部品"""
    zb = Z_PI
    c = pi_ab(PI_W / 2, PI_H / 2)
    pcb = _rrect(PI_W, PI_H, PI_R, zb, PI_T, *c)
    low = _rrect(PI_W - 8.0, PI_H - 8.0, PI_R, zb + PI_T, PI_LOW, *c)
    bot = _rrect(PI_W - 4.0, PI_H - 8.0, PI_R, zb - PI_BOT, PI_BOT, *(c + np.array([-2.0, 0.0])))
    for (x, y) in pi_xy():
        pcb = pcb.cut(_cyl(x, y, 1.35, zb - 1, zb + PI_T + 1))
        low = low.cut(_cyl(x, y, 3.0, zb, zb + PI_T + PI_LOW + 1)); bot = bot.cut(_cyl(x, y, 3.0, zb - PI_BOT - 1, zb + 1))
    body = pcb.union(low).union(bot)
    p0, p1 = pi_ab(PI_SD["a"][0], PI_SD["b"][0]), pi_ab(PI_SD["a"][1], PI_SD["b"][1])
    body = body.union(_box(p0[0], p1[0], p0[1], p1[1], zb - PI_BOT, zb))
    for k, d in PI_PORTS.items():
        p0, p1 = pi_ab(d["a"][0], d["b"][0]), pi_ab(d["a"][1], d["b"][1])
        body = body.union(_box(p0[0], p1[0], p0[1], p1[1], zb + PI_T, zb + PI_T + d["h"]))
    p0, p1 = pi_ab(PI_HDR["a"][0], PI_HDR["b"][0]), pi_ab(PI_HDR["a"][1], PI_HDR["b"][1])
    hdr = _box(p0[0], p1[0], p0[1], p1[1], zb + PI_T, zb + PI_T + PI_SOCK_H)
    p0, p1 = pi_ab(PI_HS["a"][0], PI_HS["b"][0]), pi_ab(PI_HS["a"][1], PI_HS["b"][1])
    hs = _box(p0[0], p1[0], p0[1], p1[1], zb + PI_T + 2.0, zb + PI_T + PI_HS["h"])
    return [("RPi4_board", body, "rpi4"), ("RPi4_GPIO_socket", hdr, "idc"), ("RPi4_heatsink", hs, "hs")]


def shelf():
    """Pi 4 の棚 (3D プリント): 側壁の受け 4 つに M2.5 x 8 で留める (腕 4 本)。Pi は 4 つのボスの M2.5 インサートに留める。
    40 ピンのリボン線とソケット (約 56 x 7.5) は穴を通す"""
    S = SHELF; z0 = Z_SHELF
    (x0, x1), (y0, y1) = S["x"], S["y"]
    pl = _rrect(x1 - x0, y1 - y0, 3.0, z0, SHELF_T, (x0 + x1) / 2, (y0 + y1) / 2)
    pl = pl.cut(_box(*S["slot_x"], *S["slot_y"], z0 - 1, z0 + SHELF_T + 1))                    # リボン線の穴
    for xa, xb in S["arm_x"]:
        for sg in (-1, 1):
            ya = y0 + 2 if sg < 0 else y1 - 2
            arm = _box(xa, xb, min(ya, sg * S["arm_w_end"]), max(ya, sg * S["arm_w_end"]), z0, z0 + SHELF_T)
            pl = pl.union(arm).cut(_cyl((xa + xb) / 2, sg * S["screw_y"], 1.4, z0 - 1, z0 + SHELF_T + 1))   # 受けへの M2.5 x 8
    for (x, y) in pi_xy():
        pl = pl.union(_cyl(x, y, 3.0, z0 + SHELF_T, z0 + SHELF_T + PI_BOSS))
        pl = pl.cut(_cyl(x, y, 1.6, z0 + 0.8, z0 + SHELF_T + PI_BOSS + 1))                    # M2.5 インサート (φ3.2 下穴)
    return pl


def ib_bracket_xy():
    """統合基板の押さえ 4 本: (x, 側 sg) 。x は統合基板の取付穴の x"""
    xs = sorted({round(float(x), 3) for x, _ in mks_hole_xy()})
    return [(x, sg) for x in xs for sg in (-1, 1)]


def ib_brackets():
    """統合基板の押さえ (3D プリント, 4 本): 統合基板の上面の 4 隅から側壁の受けへ。7 x 4 の棒, 穴 2 つ"""
    zt = Z_PWR + PCB_T; d = IBB; out = []
    hy = abs(mks_hole_xy()[0][1])
    for k, (x, sg) in enumerate(ib_bracket_xy()):
        ya, yb = sorted([sg * d["y_in"], sg * d["y_out"]])
        bar = _box(x - d["w"] / 2, x + d["w"] / 2, ya, yb, zt, zt + d["t"])
        bar = bar.union(_cyl(x, sg * hy, d["w"] / 2, zt, zt + d["t"]))
        bar = bar.cut(_cyl(x, sg * hy, 1.4, zt - 1, zt + d["t"] + 1)).cut(_cyl(x, sg * d["screw_y"], 1.4, zt - 1, zt + d["t"] + 1))
        out.append((f"IB_bracket_{k}", bar, "print"))
    return out


def corbels():
    """側壁の受け (箱と一体): 棚用 4 つ, 統合基板の押さえ用 4 つ。(名前, x0, x1, 上面 z, 出, ねじ |y|, 側)"""
    out = []
    for nm, (xa, xb), zt, dep, sy in CORBEL:
        for sg in (-1, 1):
            out.append((nm, xa, xb, zt, dep, sy, sg))
    zt = Z_PWR + PCB_T
    for x, sg in ib_bracket_xy():
        out.append(("ib", x - 4.0, x + 4.0, zt, IBB["corbel_out"], IBB["screw_y"], sg))
    return out


def corbel_solid(xa, xb, zt, dep, sy, sg, zf=None):
    """受け 1 つ: 壁の内面から dep 出る。上面 zt, 内側の端の下は zt - 3, そこから 45 度で壁へ。M2.5 インサートの下穴 φ3.2 x 5"""
    yi = sg * (Y_WALL - dep); yw = sg * (Y_WALL + 1.0)
    pts = [(yw, zt), (yi, zt), (yi, zt - 3.0), (sg * Y_WALL, zt - 3.0 - dep), (yw, zt - 3.0 - dep)]
    prof = cq.Workplane("YZ").workplane(offset=xa).polyline(pts).close().extrude(xb - xa)
    return prof.cut(_cyl((xa + xb) / 2, sg * sy, 1.6, zt - 5.0, zt + 1))


# 40 ピンのリボン線の通り道 (幅 50.8, 厚さ 1.3)。Pi のソケットの上から +y へ出て, 棚の切り欠きを下り,
# 棚の下を -y へ戻って J10 の -y 側から下り, J10 のソケットの上へ入る
RIB_W, RIB_T = 50.8, 1.3


def ribbon_path():
    zt = Z_PWR + PCB_T
    z_pi = Z_PI + PI_T + PI_SOCK_H                    # Pi のソケットの上面
    z_j = zt + IB["j10"]["sock_h"]                    # J10 のソケットの上面
    y_pi0 = pi_ab(0, PI_HDR["b"][0])[1]               # Pi のソケットの -y 端
    y_out = SHELF["slot_y"][0] + 0.3                  # 棚の穴の中 (Pi の辺のすぐ外)
    y_in = board_xy((0, IB["j10"]["v"][0]), 0, MKS_W, MKS_H)[1] - 2.0 - RIB_T   # J10 の -y 側
    y_j1 = board_xy((0, IB["j10"]["sock_v"][1]), 0, MKS_W, MKS_H)[1]
    z_low = Z_SHELF - 3.3                             # 棚の下
    return dict(z_pi=z_pi, z_j=z_j, y_pi0=y_pi0, y_out=y_out, y_in=y_in, y_j1=y_j1, z_low=z_low)


def ribbon():
    r = ribbon_path(); t = RIB_T
    xp = pi_ab(sum(PI_HDR["a"]) / 2, 0)[0]            # Pi の 40 ピンの中央
    xj = board_xy((sum(IB["j10"]["u"]) / 2, 0), 0, MKS_W, MKS_H)[0]   # J10 の中央
    segs = [(xp, r["y_pi0"], r["y_out"] + t, r["z_pi"], r["z_pi"] + t),            # Pi のソケットの上
            (xp, r["y_out"], r["y_out"] + t, r["z_low"], r["z_pi"] + t),           # 棚の穴を下る
            ((xp + xj) / 2, r["y_in"], r["y_out"] + t, r["z_low"], r["z_low"] + t),   # 棚の下を -y へ (少しずつ J10 へ寄る)
            (xj, r["y_in"], r["y_in"] + t, r["z_j"], r["z_low"] + t),              # J10 の -y 側を下る
            (xj, r["y_in"], r["y_j1"], r["z_j"], r["z_j"] + t)]                    # J10 のソケットの上
    rib = None
    for (xc, ya, yb, za, zb) in segs:
        b = _box(xc - RIB_W / 2, xc + RIB_W / 2, ya, yb, za, zb)
        rib = b if rib is None else rib.union(b)
    return rib


def _tube(pts, r):
    """折れ線に沿った太さ一定の線 (USB ケーブル)"""
    out = None
    for p, q in zip(pts[:-1], pts[1:]):
        p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; L = np.linalg.norm(d)
        seg = cq.Workplane("XY").circle(r).extrude(L)
        z = np.array([0, 0, 1.0]); ax = np.cross(z, d / L); s_ = np.linalg.norm(ax)
        if s_ > 1e-9:
            seg = seg.rotate((0, 0, 0), tuple(ax / s_), float(np.degrees(np.arctan2(s_, z @ (d / L)))))
        elif d[2] < 0:
            seg = seg.rotate((0, 0, 0), (1, 0, 0), 180)
        seg = seg.translate(tuple(p))
        out = seg if out is None else out.union(seg)
    for p in pts[1:-1]:
        out = out.union(cq.Workplane("XY").sphere(r).translate(tuple(p)))
    return out


USB_A_PLUG = dict(L=16.0, W=16.0, H=7.5, exit=11.0)      # L 型 USB-A プラグの外形 (差す向きの長さ, 幅, 高さ) と線の出る位置 (差し口から)
USB_B_PLUG = dict(L=18.0, W=16.0, H=14.0, exit=13.0)     # L 型 USB-B プラグ
CABLE_R = 2.25


def usb_parts():
    """Pi 4 の USB 2.0 の 2 口 (重なった下と上) から MKS の USB-B へ, L 型プラグの USB の線 2 本。
    v0.9: どちらもバッテリの抜き取り路 (|y| <= 17) の外 (Pi の右の USB 2.0) から出す。
    下の口 (下向きの L) → 右の脇を下りて中段 MKS (右に口)。上の口 (右向きの L) → 右の壁を下り, 積層の前を左へ渡って下段 MKS (左に口)"""
    out = []
    A = USB_A_PLUG; Bp = USB_B_PLUG
    xa0 = pi_ab(PI_PORTS["usb2"]["a"][1], 0)[0]                      # USB の差し口 (前)
    yc = pi_ab(0, sum(PI_PORTS["usb2"]["b"]) / 2)[1]
    zl, zu = Z_PI + PI_T + USB_LO, Z_PI + PI_T + USB_HI
    xe = xa0 + A["exit"]
    for k, zc in (("A_to_MKS1", zl), ("A_to_MKS0", zu)):
        out.append((f"USB_plug_{k}", _box(xa0, xa0 + A["L"], yc - A["W"] / 2, yc + A["W"] / 2, zc - A["H"] / 2, zc + A["H"] / 2), "usb_plug"))
    ends = {}
    for k, (zb, rot) in (("MKS1", (Z_MKS1, 0)), ("MKS0", (Z_MKS0, 180))):
        (ux0, ux1), (vy0, vy1), h = MKS_CONN["usb"]
        p0, p1 = board_xy((ux0, vy0), rot, MKS_W, MKS_H), board_xy((ux1, vy1), rot, MKS_W, MKS_H)
        xc = (p0[0] + p1[0]) / 2; sg = -1 if rot == 0 else 1
        ye = STACK_C[1] + sg * MKS_H / 2; zcb = zb + PCB_T + (h - PCB_T) / 2
        y_out = ye + sg * Bp["L"]
        out.append((f"USB_plug_B_{k}", _box(xc - Bp["W"] / 2, xc + Bp["W"] / 2, min(ye, y_out), max(ye, y_out), zcb - Bp["H"] / 2, zcb + Bp["H"] / 2), "usb_plug"))
        ends[k] = np.array([xc + Bp["W"] / 2, ye + sg * Bp["exit"], zcb])
    p = ends["MKS1"]; yw = -45.5
    out.append(("cable_USB_MKS1", _tube([p, (p[0] + 14.0, yw, p[2]), (xe, yw, p[2]), (xe, yc, p[2]), (xe, yc, zl - A["H"] / 2)], CABLE_R), "cable"))
    p = ends["MKS0"]; zx = -45.0; xx = STACK_X0 + MKS_W + 5.0          # 積層の前 (x 63) を左右に渡る
    out.append(("cable_USB_MKS0", _tube([p, (p[0] + 12.0, 44.0, p[2]), (xx, 44.0, zx), (xx, -44.0, zx), (88.0, -46.0, zx),
                                         (88.0, -46.0, zu - 7.0), (xe, -42.0, zu), (xe, yc - A["W"] / 2, zu)], CABLE_R), "cable"))
    return out


def inserts_R():
    """v0.9: 箱と棚の M2.5 インサート (床の支柱 4, 側壁の受け 8, 棚のボス 4, 前面パネルのボス 4)。(名前, 形, 材料)"""
    import actuator as ACT
    I = ACT.INS25; out = []
    def vert(x, y, z_top):
        return _cyl(x, y, I["od"] / 2, z_top - I["L"], z_top).cut(_cyl(x, y, I["id"] / 2, z_top - I["L"] - 1, z_top + 1))
    for j, (x, y) in enumerate(mks_hole_xy()):
        out.append((f"ins_M25_post_{j}", vert(x, y, Z_MKS0), "insert25"))
    for j, (nm, xa, xb, zt, dep, sy, sg) in enumerate(corbels()):
        out.append((f"ins_M25_{nm}_corbel_{j}", vert((xa + xb) / 2, sg * sy, zt), "insert25"))
    for j, (x, y) in enumerate(pi_xy()):
        out.append((f"ins_M25_shelf_{j}", vert(x, y, Z_SHELF + SHELF_T + PI_BOSS), "insert25"))
    x0 = FP["pcb_x"][1]
    for j, (y, z) in enumerate(FP["boss"]):
        w = cq.Workplane("YZ").workplane(offset=x0).center(y, z)
        out.append((f"ins_M25_fp_{j}", w.circle(I["od"] / 2).extrude(I["L"]).cut(w.circle(I["id"] / 2).extrude(I["L"])), "insert25"))
    return out


def standoffs():
    """MKS 2 枚と統合基板の積層の M2.5 x 20 スペーサ (オスメス)。v0.9: 棚の 30 mm スペーサはやめた"""
    out = []
    for k, (z0, z1) in enumerate([(Z_MKS0 + PCB_T, Z_MKS1), (Z_MKS1 + PCB_T, Z_PWR)]):
        for j, (x, y) in enumerate(mks_hole_xy()):
            out.append((f"standoff_M25x20_{k}{j}", _hex(x, y, 5.0, z0, z1), "brass"))
    return out


def front_panel():
    f = FP
    out = []
    (x0, x1) = f["pcb_x"]
    pcb = cq.Workplane("YZ").workplane(offset=x0).center((f["y"][0] + f["y"][1]) / 2, (f["z"][0] + f["z"][1]) / 2) \
        .rect(f["y"][1] - f["y"][0], f["z"][1] - f["z"][0]).extrude(x1 - x0).edges("|X").fillet(3.0)
    pcb = pcb.union(_box(f["back_x"], x0, -30.0, 30.0, -14.0, 30.0))       # 裏側の部品 (ドライバ IC, コネクタ) の最大高さ
    for (y, z) in f["boss"]:
        pcb = pcb.cut(cq.Workplane("YZ").workplane(offset=x0 - 1).center(y, z).circle(1.35).extrude(x1 - x0 + 2))
        pcb = pcb.cut(_box(f["back_x"] - 1, x0, y - 3.5, y + 3.5, z - 3.5, z + 3.5))
    out.append(("FP_board", pcb, "fp_board"))
    L = f["led"]
    out.append(("FP_LED_matrix_8x8", _box(*L["x"], *L["y"], *L["z"]), "fp_led"))
    return out


def _cyl_x(y, z, r, x0, x1):
    return cq.Workplane("YZ").workplane(offset=min(x0, x1)).center(y, z).circle(r).extrude(abs(x1 - x0))


def switches():
    """v0.10: 後壁の押しボタン 2 つと蓋の緊急停止 (仮の形)"""
    d = REAR_BTN; out = []
    for y, nm in d["ys"]:
        z = d["z"]
        s = _cyl_x(y, z, d["cap_d"] / 2, X_REAR_OUT - d["cap_h"], X_REAR_OUT)                    # 押し棒 (外)
        s = s.union(_cyl_x(y, z, d["nut_d"] / 2, X_REAR_OUT - d["nut_t"], X_REAR_OUT))              # ナット (外)
        s = s.union(_cyl_x(y, z, 3.5, X_REAR_OUT, X_REAR_IN))                                       # 壁の中のねじ
        s = s.union(_cyl_x(y, z, d["body_d"] / 2, X_REAR_IN, X_REAR_IN + d["body_L"]))             # 胴と端子 (中)
        out.append((nm, s, "sw_btn"))
    e = ESTOP; zt = e["z_lid"] + e["lid_t"]; zr = e["z_lid"] - e["ring_t"]
    head = _cyl(e["x"], e["y"], e["bezel_d"] / 2, zt, zt + e["bezel_h"]).union(
        _cyl(e["x"], e["y"], e["head_d"] / 2, zt + e["bezel_h"], zt + e["head_h"]))
    out.append(("ESTOP_head", head, "estop_head"))
    body = _cyl(e["x"], e["y"], e["nut_d"] / 2, zr - e["nut_h"], zr).union(_cyl(e["x"], e["y"], 7.8, zr, zt))
    body = body.union(_cyl(e["x"], e["y"], e["body_d"] / 2, e["z_bottom"], zr - e["nut_h"]))
    out.append(("ESTOP_body", body, "estop_body"))
    return out


def lid_features_R():
    """v0.10: 蓋に足す形と削る形 (R 座標): 緊急停止の穴 φ16.4 と下側の厚み 1.5 の輪"""
    e = ESTOP; zr = e["z_lid"] - e["ring_t"]
    add = _cyl(e["x"], e["y"], e["ring_r"], zr, e["z_lid"] + 0.01)
    cut = _cyl(e["x"], e["y"], e["hole_d"] / 2, zr - 1, e["z_lid"] + e["lid_t"] + 1)
    return add, cut


def to_F(s):
    return s.rotate((0, 0, 0), (0, 0, 1), 180)


def parts_R():
    p = [("battery_4S", _box(*BATT["x"], *BATT["y"], *BATT["z"]), "battery")]
    p += mks_board(0, Z_MKS0, 180)        # 下段: エンコーダ端子が後ろ, モータ端子が右 (-y)
    p += mks_board(1, Z_MKS1, 0)          # 中段: エンコーダ端子が前, モータ端子が左 (+y)
    p.append(("PWR_IO_board", pwr_board(), "pwr"))      # 統合基板 v0.6 (部品の名前は hardware v0.6 のまま)
    p += ib_parts()
    p += pi4()
    p.append(("Pi_shelf", shelf(), "print"))
    p += ib_brackets()
    p.append(("ribbon_40P", ribbon(), "ribbon"))
    p += usb_parts()
    p += standoffs()
    p += front_panel()
    p += switches()
    p += inserts_R()
    return p


def body_inner_parts():
    return [(nm, to_F(s), mat) for nm, s, mat in parts_R()]


def box_features_R(zf, x_wall_in, x_wall_out):
    """箱に一体で作る部分 (R 座標): 床の支柱, バッテリの仕切り, 前面パネルのボス, 前壁の窓と穴"""
    add = None
    for (x, y) in mks_hole_xy():
        post = _cyl(x, y, 3.0, zf, Z_MKS0).cut(_cyl(x, y, 1.6, zf + 1.0, Z_MKS0))     # M2.5 インサート (φ3.2 下穴)
        add = post if add is None else add.union(post)
    d = DIVIDER
    add = add.union(_box(*d["x"], *d["y"], zf, d["z_top"]))
    for nm, xa, xb, zt, dep, sy, sg in corbels():                                   # v0.9: 棚と統合基板の押さえの受け
        add = add.union(corbel_solid(xa, xb, zt, dep, sy, sg))
    for (y, z) in FP["boss"]:
        b = cq.Workplane("YZ").workplane(offset=FP["pcb_x"][1]).center(y, z).circle(3.0).extrude(x_wall_in - FP["pcb_x"][1] + 0.5)
        add = add.union(b.cut(cq.Workplane("YZ").workplane(offset=FP["pcb_x"][1]).center(y, z).circle(1.6).extrude(4.5)))
    L = FP["led"]
    cut = _box(x_wall_in - 1, x_wall_out + 1, L["y"][0] - 0.4, L["y"][1] + 0.4, L["z"][0] - 0.4, L["z"][1] + 0.4)
    d = REAR_BTN                                                                    # v0.10: 後壁の押しボタンの穴とガード
    for y, _nm in d["ys"]:
        z = d["z"]
        g = _cyl_x(y, z, d["guard_out"] / 2, X_REAR_OUT - d["guard_h"], X_REAR_OUT + 0.5).cut(
            _cyl_x(y, z, d["guard_in"] / 2, X_REAR_OUT - d["guard_h"] - 1, X_REAR_OUT))
        add = add.union(g)
        cut = cut.union(_cyl_x(y, z, d["hole_d"] / 2, X_REAR_OUT - 1, X_REAR_IN + 1))
    return add, cut
