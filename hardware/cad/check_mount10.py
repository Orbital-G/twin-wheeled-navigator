"""v0.10 の確認 (v0.9 に足した: スイッチと緊急停止, PH コネクタ): バッテリを上へ抜く通り道に何も無いか, 固定まわりのすきま
使い方: python3 check_mount10.py ../out10_nospring
"""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, trimesh, fcl
import elec

OUT = sys.argv[1]
D = json.load(open(f"{OUT}/model_data.json"))
names = [nm for link, nm, mat, g in D["report"] if link == "base"]
M = {nm: trimesh.load(f"{OUT}/parts_stl/{nm}.stl") for nm in names}


def obj(m):
    b = fcl.BVHModel(); b.beginModel(len(m.vertices), len(m.faces)); b.addSubModel(m.vertices, m.faces); b.endModel()
    return fcl.CollisionObject(b, fcl.Transform())


O = {nm: obj(m) for nm, m in M.items()}


def dist(a, b):
    r = fcl.DistanceResult(); fcl.distance(O[a], O[b], fcl.DistanceRequest(), r); return r.min_distance


B = elec.BATT
zl = 51.5                                            # 蓋の下面
path = trimesh.creation.box(extents=(B["x"][1] - B["x"][0], B["y"][1] - B["y"][0], zl - B["z"][1] - 0.2))
path.apply_translation(((B["x"][0] + B["x"][1]) / 2, 0, (B["z"][1] + zl) / 2))
po = obj(path)
hits = []
for nm, o in O.items():
    if nm.startswith("battery"): continue
    r = fcl.DistanceResult(); d = fcl.distance(po, o, fcl.DistanceRequest(), r)
    if r.min_distance < 1.0: hits.append((nm, round(r.min_distance, 2)))
res = {"battery_path_box": dict(x=B["x"], y=B["y"], z=(B["z"][1], zl)), "battery_path_hits_lt_1mm": hits}
pairs = [("IB_bracket_0", "IB_J2_VH_R"), ("IB_bracket_1", "IB_J3_VH_L"), ("IB_bracket_2", "IB_XT60"), ("IB_bracket_3", "IB_J10_IDC_2x20"),
         ("Pi_shelf", "body_box"), ("RPi4_board", "body_lid") if "body_lid" in M else ("RPi4_board", "body_box"),
         ("battery_4S", "FP_board"), ("cable_USB_MKS0", "body_box"), ("cable_USB_MKS1", "body_box"), ("ribbon_40P", "Pi_shelf"),
         ("USB_plug_A_to_MKS0", "battery_4S"), ("USB_plug_A_to_MKS1", "battery_4S"), ("cable_USB_MKS0", "battery_4S"), ("cable_USB_MKS1", "battery_4S"),
         ("ESTOP_body", "battery_4S"), ("ESTOP_body", "FP_board"), ("ESTOP_body", "RPi4_board"), ("ESTOP_body", "Pi_shelf"), ("ESTOP_body", "cable_USB_MKS0"),
         ("ESTOP_body", "body_box"), ("ESTOP_head", "ins_M3_lid_1"),
         ("SW_power_button", "act_shell_back_cup_L"), ("SW_cal_button", "act_shell_back_cup_R"), ("SW_power_button", "act_shell_ring_cap_L"),
         ("SW_cal_button", "act_shell_ring_cap_R"), ("SW_power_button", "SW_cal_button"),
         ("IB_J12_PH2", "IB_bracket_1"), ("IB_J13_PH2", "IB_bracket_0"), ("IB_J14_PH2", "IB_bracket_3"), ("IB_J9_PH3", "IB_bracket_1"),
         ("IB_J4_PH6", "IB_bracket_2"), ("IB_J14_PH2", "IB_J10_IDC_2x20"), ("IB_J11_PH4", "IB_IMU_qwiic"), ("IB_J11_PH4", "ribbon_40P"),
         ("IB_J14_PH2", "ribbon_40P"), ("IB_J12_PH2", "Pi_shelf"), ("IB_J4_PH6", "Pi_shelf")]
res["clearance_mm"] = {f"{a} - {b}": round(dist(a, b), 2) for a, b in pairs if a in M and b in M}
# 脚の線の束の通り道 (箱の側壁の線の穴 R (20, 30) の真下, x 13..30) と受けの x 範囲
e = elec.ESTOP
res["estop"] = dict(xy=(e["x"], e["y"]), hole_d=e["hole_d"], lid_t_at_hole=e["lid_t"] + e["ring_t"],
                    below_lid_mm=round(e["z_lid"] - e["ring_t"] - e["z_bottom"], 1), battery_top=elec.BATT["z"][1])
res["rear_buttons"] = dict(z=elec.REAR_BTN["z"], y=[y for y, _ in elec.REAR_BTN["ys"]], hole_d=elec.REAR_BTN["hole_d"])
res["corbel_x_ranges"] = sorted({(round(xa, 2), round(xb, 2)) for (_, xa, xb, *_r) in elec.corbels()})
print(json.dumps(res, ensure_ascii=False, indent=1))
json.dump(res, open(f"{OUT}/views/mount_check.json", "w"), ensure_ascii=False, indent=1)
