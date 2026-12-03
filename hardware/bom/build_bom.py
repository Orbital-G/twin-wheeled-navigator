"""Twin-Wheeled Robot (WALTER) hardware v0.10 の部品表 (統合基板 v0.7, 基板の外, FOC ドライバ改造) を Excel にする。
DigiKey に取り込む表 (twr_hw_v0.10_digikey.csv) も同時に作る。顔パネルの部品は別の表 (あとで)"""
import csv
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.formatting.rule import FormulaRule
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

FONT = "Yu Gothic"
F = lambda **k: Font(name=FONT, size=k.pop("size", 10), **k)
FILL = lambda h: PatternFill("solid", start_color=h, end_color=h)
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
COLORS = {"JLC": ("DDEBF7", None), "DigiKey": ("FCE4D6", None), "手持ち": ("E2EFDA", None),
          "その他の店": ("EADCF4", None)}

# (手持ち, ブロック, 部品, 何をする部品か, 数, 型番・値, 形, 単価, LCSC, 誰が付けるか, メモ, 購入先)
ROWS = [
 (True,"電源の入口","J1 バッテリのコネクタ","バッテリの XT60 を挿す。右の側面へ向ける",1,"Amass XT60PW-M (オス, 横向き)","THT",62,"-","手持ち (THT)","手持ちあり。2 枚作るなら 2 個要る","手持ち"),
 (False,"電源の入口","Q1, Q2 電源スイッチの MOSFET","2 個を背中合わせにして、切った時と逆につないだ時に両方向とも止める。入れている間は回生もバッテリへ戻る",2,"Diodes DMP4015SPSQ-13 (P-ch 40 V 7 mΩ)","PowerDI5060-8",168,"C384564","JLC 拡張","裏に大きな放熱パッドがあり手付けが難しいので JLC に付けてもらう (v0.10)。JLC 1.05 ドル。Q5 と同じ部品","JLC"),
 (False,"電源の入口","Q3 小さなスイッチ","EN が H の時に Q1, Q2 のゲートを引いて入れる",1,"2N7002","SOT-23",3,"C8545","JLC 基本",None,"JLC"),
 (False,"電源の入口","R1 抵抗 100k","普段は Q1, Q2 を切っておく",1,"100 kΩ","0603",1,"C25803","JLC 基本",None,"JLC"),
 (False,"電源の入口","R2 抵抗 47k","Q3 から Q1, Q2 のゲートを引く。C1 と組んでゆっくり入れる",1,"47 kΩ","0603",1,"C25819","JLC 基本",None,"JLC"),
 (False,"電源の入口","C1 コンデンサ 100n","入れた瞬間の突入電流を約 2 A に抑える",1,"100 nF 50 V","0603",1,"C14663","JLC 基本","電池電圧がかかるので 50 V 品","JLC"),
 (False,"電源の入口","D1 ツェナー 12 V","Q1, Q2 のゲートに 12 V より大きい電圧をかけない",1,"BZT52C12","SOD-123",3,"C19077410","JLC 推奨拡張",None,"JLC"),
 (False,"電源ボタン","R5 抵抗 10k","電源ボタン (J12) へ出す電池電圧の電流を制限する",1,"10 kΩ","0603",1,"C25804","JLC 基本",None,"JLC"),
 (False,"電源ボタン","D3, D4, D6 ダイオード","ボタン、保持、Pi の切断の信号が逆に流れないようにする",3,"1N4148W","SOD-123",2,"C81598","JLC 基本",None,"JLC"),
 (False,"電源ボタン","R6, R7 抵抗 47k","ボタンと保持の信号を EN へ送る",2,"47 kΩ","0603",1,"C25819","JLC 基本",None,"JLC"),
 (False,"電源ボタン","R8 抵抗 100k","何もしない時は EN を L にしておく",1,"100 kΩ","0603",1,"C25803","JLC 基本",None,"JLC"),
 (False,"電源ボタン","D5 ツェナー 12 V","EN を 12 V までに抑える (D1 と同じ部品)",1,"BZT52C12","SOD-123",3,"C19077410","JLC 推奨拡張",None,"JLC"),
 (False,"電源ボタン","Q4 小さなスイッチ","EN を引き下げて電源を切る (Pi の指示か長押し)",1,"2N7002","SOT-23",3,"C8545","JLC 基本",None,"JLC"),
 (False,"電源ボタン","C6 コンデンサ 10µ","長押し 5 秒のタイマ。切った後しばらく入り直さないようにもする",1,"10 µF 25 V","0805",2,"C15850","JLC 基本",None,"JLC"),
 (False,"電源ボタン","R9 抵抗 1M","長押しタイマ (C6 を放電する)",1,"1 MΩ","0603",1,"C22935","JLC 基本",None,"JLC"),
 (False,"電源ボタン","R10 抵抗 2.2M","長押しタイマ (押している間 C6 を充電する)",1,"2.2 MΩ","0603",1,"C22938","JLC 推奨拡張",None,"JLC"),
 (False,"電源ボタン","R11 抵抗 1k","Pi の GPIO17 から流れる電流を制限する",1,"1 kΩ","0603",1,"C21190","JLC 基本",None,"JLC"),
 (False,"電源ボタン","R12 抵抗 100k","ボタンの電圧を Pi が読める 3 V 前後に下げる (上側)",1,"100 kΩ","0603",1,"C25803","JLC 基本",None,"JLC"),
 (False,"電源ボタン","R13 抵抗 22k","同じく (下側)",1,"22 kΩ","0603",1,"C31850","JLC 基本",None,"JLC"),
 (False,"電源ボタン","C7 コンデンサ 100n","ボタンのチャタリングをならす",1,"100 nF","0603",1,"C14663","JLC 基本",None,"JLC"),
 (False,"電流と電圧","R3 シャント抵抗 2 mΩ","流れる電流を小さな電圧に変える (40 A で 80 mV)",1,"2 mΩ 1% 3 W (Bourns CRE2512-FZ-R002E-3)","2512",119,"-","自分 (DigiKey)","Bourns CRE2512-FZ-R002E-3 (2 mΩ 1% 3 W), DigiKey 119 円","DigiKey"),
 (False,"電流と電圧","U1 電流と電圧の計測 IC","電池の電圧と電流を測り、Pi へ I2C で送る (アドレス 0x40)",1,"TI INA226AIDGSR","MSOP-10",121,"C49851","JLC 拡張","0.5 mm ピッチで手付けが難しいので JLC に付けてもらう (v0.10)。JLC 0.76 ドル","JLC"),
 (False,"電流と電圧","C2 コンデンサ 100n","U1 の電源をきれいにする",1,"100 nF","0603",1,"C14663","JLC 基本",None,"JLC"),
 (False,"電流と電圧","R4 抵抗 10k","U1 の ALERT のプルアップ",1,"10 kΩ","0603",1,"C25804","JLC 基本",None,"JLC"),
 (False,"保護と分配","D2 TVS ダイオード","電圧の跳ね上がり (コネクタの抜けなど) を吸収する",1,"SMBJ24A","SMB",9,"C19077578","JLC 推奨拡張",None,"JLC"),
 (False,"保護と分配","C3 電解コンデンサ 220µ","電池の線の電圧を安定させる",1,"220 µF 35 V (GVT1V227M0810CNVC)","SMD 8 x 10",15,"C2983323","JLC 推奨拡張","高さ 10.5 mm","JLC"),
 (False,"保護と分配","C4, C5 コンデンサ 10µ","同じく (速い変動用)",2,"10 µF 50 V","1206",5,"C13585","JLC 基本",None,"JLC"),
 (False,"保護と分配","F1, F2 ヒューズ 10 A","MKS ごとのヒューズ。片方が壊れても、もう片方と Pi は残る",2,"Eaton TR1-2410FA10-R (10 A)","2410",153,"-","自分 (DigiKey)","Eaton TR1-2410FA10-R (10 A, 2410)。DigiKey 153 円。0451010.MRL は DigiKey に無い","DigiKey"),
 (False,"保護と分配","J2, J3 JST VH 2P (縦型)","MKS の電源線をつなぐ。ロック付きで振動で抜けにくい (J2: 右脚 MKS, J3: 左脚 MKS)",2,"JST B2P-VH(LF)(SN)","THT",26,"-","自分 (DigiKey)","DigiKey 26 円。1 ピン 10 A, 高さ 9.4 mm。XH は 1 ピン 3 A なので VH にした","DigiKey"),
 (False,"保護と分配","F3 ヒューズ 2 A","5 V 系 (Pi 4, 顔パネル) のヒューズ",1,"Littelfuse 0466002.NR (2 A)","1206",206,"-","自分 (DigiKey)","Littelfuse 0466002.NR, DigiKey 206 円","DigiKey"),
 (False,"緊急停止","Q5 モータの電源スイッチ","緊急停止の NC が閉じている間だけ MKS 2 枚へ電源を通す。中のダイオードで切れている間も回生は電池へ戻る",1,"Diodes DMP4015SPSQ-13 (Q1, Q2 と同じ)","PowerDI5060-8",168,"C384564","JLC 拡張","v0.10 で足した","JLC"),
 (False,"緊急停止","R20 抵抗 100k","普段は Q5 を切っておく",1,"100 kΩ","0603",1,"C25803","JLC 基本",None,"JLC"),
 (False,"緊急停止","D9 ツェナー 12 V","Q5 のゲートに 12 V より大きい電圧をかけない (D1 と同じ部品)",1,"BZT52C12","SOD-123",3,"C19077410","JLC 推奨拡張",None,"JLC"),
 (False,"緊急停止","C13 コンデンサ 100n","Q5 をゆっくり入れて MKS の電解コンデンサへの突入電流を抑える",1,"100 nF 50 V","0603",1,"C14663","JLC 基本",None,"JLC"),
 (False,"緊急停止","R21 抵抗 47k","Q6 から Q5 のゲートを引く",1,"47 kΩ","0603",1,"C25819","JLC 基本",None,"JLC"),
 (False,"緊急停止","Q6 小さなスイッチ","緊急停止が閉じている時だけ Q5 を入れる",1,"2N7002","SOT-23",3,"C8545","JLC 基本",None,"JLC"),
 (False,"緊急停止","R22 抵抗 10k","緊急停止が開くか線が抜けると Q6 を切る。Pi のピンのプルアップや誤った出力に負けない強さ",1,"10 kΩ","0603",1,"C25804","JLC 基本",None,"JLC"),
 (False,"緊急停止","R23 抵抗 47k","Pi の GPIO26 で緊急停止の状態を読む。Pi から緊急停止を解除できないよう大きめ",1,"47 kΩ","0603",1,"C25819","JLC 基本",None,"JLC"),
 (False,"緊急停止","R24 抵抗 1k","緊急停止の線が GND に触れても 3.3 V を守る",1,"1 kΩ","0603",1,"C21190","JLC 基本",None,"JLC"),
 (False,"5 V 電源","U2 降圧 IC","電池の 12〜17 V から 5 V 3 A を作る (Pi 4, 顔パネル)",1,"Diodes AP63301QWU-7","TSOT-23-6",199,"-","自分 (DigiKey)","AP63300WU-7 が入荷待ちなので替えた (v0.10)。同じ形とピン配置, 軽い負荷でも PWM のまま。DigiKey 199 円 (在庫 161, 2026-12-03)。ピッチ 0.95 mm で手付けできる","DigiKey"),
 (False,"5 V 電源","L1 コイル 6.8µ","降圧に使う",1,"6.8 µH Bourns SRN6045TA-6R8M","SMD 6 x 6",77,"-","自分 (DigiKey)","Bourns SRN6045TA-6R8M, DigiKey 77 円。高さ 4.5 mm","DigiKey"),
 (False,"5 V 電源","C8, C9 コンデンサ 10µ","降圧の入力",2,"10 µF 50 V","1206",5,"C13585","JLC 基本",None,"JLC"),
 (False,"5 V 電源","C10 コンデンサ 100n","降圧のブートストラップ",1,"100 nF","0603",1,"C14663","JLC 基本",None,"JLC"),
 (False,"5 V 電源","C11, C12 コンデンサ 22µ","降圧の出力",2,"22 µF 10 V","0805",2,"C45783","JLC 基本",None,"JLC"),
 (False,"5 V 電源","R14 100k, R15 12k","電池が約 11.0 V より下がったら 5 V を止める",2,"100 kΩ, 12 kΩ","0603",1,"C25803, C22790","JLC 基本","12.4k が JLC の基本部品に無いので 12k にした (10.7 V → 11.0 V)","JLC"),
 (False,"5 V 電源","R16 27k, R17 5.1k","出力を 5.04 V に決める",2,"27 kΩ, 5.1 kΩ","0603",1,"C22967, C23186","JLC 基本","18.7k が基本部品に無いので組を替えた (5.08 V → 5.04 V)","JLC"),
 (False,"コネクタ","J4 JST PH 6P (縦型)","顔パネル (5 V, 3.3 V, GND, SDA, SCL, INT)。顔パネルはあとで設計",1,"JST B6B-PH-K-S","PH 6P 縦",46,"-","自分 (DigiKey)","v0.10 で SH 8P から替えた (自分で圧着しやすい)。DigiKey 46 円","DigiKey"),
 (False,"コネクタ","J9 JST PH 3P (縦型)","Pi のデバッグ UART (GND, TXD, RXD)",1,"JST B3B-PH-K-S","PH 3P 縦",26,"-","自分 (DigiKey)","DigiKey 26 円","DigiKey"),
 (False,"コネクタ","J11 JST PH 4P (縦型)","IMU (GND, 3.3 V, SDA, SCL。STEMMA と同じ並び)",1,"JST B4B-PH-K-S","PH 4P 縦",33,"-","自分 (DigiKey)","DigiKey 33 円 (在庫 83,431)。IMU へは PH-SH の既製の線 (Adafruit 4424)","DigiKey"),
 (False,"コネクタ","J12, J13, J14 JST PH 2P (縦型)","電源ボタン, キャリブのボタン, 緊急停止 (NC) へ",3,"JST B2B-PH-K-S","PH 2P 縦",20,"-","自分 (DigiKey)","DigiKey 20 円","DigiKey"),
 (False,"コネクタ","R25 抵抗 1k","キャリブのボタンの線から Pi の GPIO5 を守る",1,"1 kΩ","0603",1,"C21190","JLC 基本",None,"JLC"),
 (False,"コネクタ","J10 2x20 箱型ヘッダ","40 ピンのリボン線で Pi 4 の 40 ピンとつなぐ (I2C, UART, 電源ボタンの信号, Pi 4 への 5 V)",1,"On Shore 302-S401 (2x20 箱型, 縦)","THT",129,"-","自分 (DigiKey)","DigiKey 129 円。切り欠きがあるのでリボン線を逆に挿せない","DigiKey"),
 (False,"コネクタ","D7 LED 緑 + 抵抗 1k","5 V が出ている印",1,"LED 緑 (19-217/GHC), 1 kΩ","0603",3,"C2986059, C21190","JLC 推奨拡張, 基本",None,"JLC"),
 (False,"コネクタ","D8 LED 青 + 抵抗 1k","Pi の状態表示 (GPIO24)",1,"LED 青 (19-217/BHC), 1 kΩ","0603",3,"C2986058, C21190","JLC 推奨拡張, 基本",None,"JLC"),
 (False,"基板","基板","JLCPCB の 2 層 1 oz。組立を頼む時は 5 枚作って 2 枚を組む",1,"68.5 x 54.76 mm",None,60,None,None,"送料は別","JLC"),
 (True,"基板の外","Raspberry Pi 4 Model B","ロボットの頭脳 (方策の計算, MKS との通信)。Pi Zero 2W が手に入りにくいので替えた",1,"Raspberry Pi 4 Model B (2 GB 以上)","85 x 56",11126,None,"基板の外","手持ちとして合計から外してある (Pi Zero の時と同じ)。買う時は A 列を FALSE, N 列を買う店に。DigiKey の 2 GB は 11,126 円 (在庫 0)","手持ち"),
 (False,"基板の外","40 ピンのリボン線","J10 と Pi 4 の 40 ピンをつなぐ (1 番どうし)",1,"Adafruit 1988 (2x20 メス-メス, 約 150 mm)",None,480,None,"基板の外 (DigiKey)","DigiKey 1528-2235-ND, 2.95 ドル (円の値段は未確認, 1 ドル 160 円で約 480 円)。余りは棚の下で折る","DigiKey"),
 (False,"基板の外","IMU モジュール (Qwiic)","胴体の傾きと角速度を測る。方策の入力になる",1,"Adafruit 4692 LSM6DSO32 (STEMMA QT / Qwiic)","25.6 x 17.8",2060,None,"基板の外 (DigiKey)","加速度 ±32 g, ジャイロ ±2000 dps, 16 bit, 最大 6.7 kHz, I2C 0x6A。DigiKey 2,060 円 (在庫 89)","DigiKey"),
 (False,"基板の外","IMU の線 (PH 4P ↔ SH 4P)","J11 (PH) と IMU の STEMMA QT (SH) をつなぐ。SH は圧着しなくてよい",1,"Adafruit 4424 (JST PH 4P ↔ JST SH 4P, 200 mm)",None,157,None,"基板の外 (DigiKey)","DigiKey 157 円 (在庫 673)。黒 GND, 赤 V+, 青 SDA, 黄 SCL。余りは IMU の横で束ねる","DigiKey"),
 (True,"基板の外","USB の線 (A-B, L 型)","Pi 4 の USB-A と各 MKS の USB-B を直接つなぐ",2,"USB 2.0 A オス (L 型, 横向き) ↔ B オス (L 型), 30 cm 前後",None,1000,None,"基板の外","手持ちあり (2026-12-02)。箱の中では真っすぐのプラグは入らない (Pi 側は前面パネルまで 24 mm, MKS 側は壁まで 25 mm)。手持ちが真っすぐなら L 型の変換アダプタを足す","手持ち"),
 (False,"基板の外","電源線","J2, J3 (VH) から各 MKS の J3 (ネジ端子) へ",1,"シリコン線 18 AWG 赤黒 各 30 cm",None,300,None,"基板の外",None,"その他の店"),
 (True,"基板の外","Pi 4 の棚 (3D プリント)","Pi 4 を載せる板。側壁の受け 4 つに留める腕 4 本, リボン線を通す穴, M2.5 インサートのボス 4 つ",1,"PETG など, 84.5 x 103 (腕まで) x 3 + ボス 2 mm (約 16 g, 充填込み)",None,50,None,"基板の外 (自分で印刷)","STL は hardware v0.10 の print_stl/Pi_shelf.stl","手持ち"),
 (True,"基板の外","統合基板の押さえ (3D プリント)","統合基板の 4 隅を側壁の受けに留める (IMU が積層ごと揺れるのを抑える)",4,"PETG など, 幅 6 x 厚さ 4 x 長さ約 33 の棒, 穴 2 つ (約 1 g)",None,5,None,"基板の外 (自分で印刷)","STL は hardware v0.10 の print_stl/IB_bracket_x4.stl (4 本とも同じ形)","手持ち"),
 (False,"基板の外","M2.5 インサートとねじ (棚と押さえ)","インサート 12 (棚のボス 4, 側壁の受け 8)。ねじ: Pi 4 → 棚 M2.5 x 5 を 4, 棚 → 受け M2.5 x 6 を 4, 押さえ → 受け M2.5 x 8 を 4, 押さえ → 統合基板 → 20 mm スペーサ M2.5 x 10 を 4",1,"M2.5 インサート x12 (長さ 4 以下, 下穴 φ3.2 x 5 に合うもの), M2.5 なべ小ねじ 5, 6, 8, 10 mm 各 4",None,350,None,"基板の外","箱の床の支柱と同じインサート。値段は目安","その他の店"),
 (False,"基板の外","Pi 4 のヒートシンク (付けるとよい)","箱を閉じると熱がこもるので SoC に貼る",1,"Pi 4 用ヒートシンク (SoC 用, 高さ 10 mm 以下)",None,300,None,"基板の外","上の蓋まで 9 mm 以上あく","その他の店"),
 (False,"基板の外","M2.5 スペーサ 3 mm とねじ","IMU モジュールを固定する",4,"M2.5 x 3 + M2.5 x 5 ねじ",None,40,None,"基板の外","棚と押さえの M2.5 と一緒に買う","その他の店"),
 (False,"基板の外","押しボタン (電源, キャリブ)","後壁に付ける押しボタン 2 つ (押している間だけ ON)。電源は J12, キャリブは J13 へ",2,"E-Switch PS1024ABLK (穴 φ7.2, M7 ナット)",None,274,None,"基板の外 (DigiKey)","DigiKey 274 円 (在庫 3,789)。端子ははんだ付け。箱の後壁のガードの中に付ける","DigiKey"),
 (True,"基板の外","緊急停止スイッチ","蓋に付ける。押すと MKS 2 枚の電源だけ切れる (Pi 4 は動いたまま)。J14 へ",1,"手持ち (ねじ φ16, NC 接点を使う)",None,0,None,"基板の外","手持ち。蓋の穴 φ16.4 (φ16.2 相当), 付属のナットで蓋 (穴のまわり 4 mm) をはさむ。蓋の下に使える長さ 34.5","手持ち"),
 (False,"基板の外","VH のハウジング 2P","J2, J3 に挿す側 (電源線 2 本分)",2,"JST VHR-2N",None,16,None,"基板の外",None,"DigiKey"),
 (False,"基板の外","VH の端子","VH のハウジングに入れる (2 本 x 2, 残りは予備)",100,"JST SVH-21T-P1.1 (18〜22 AWG), 100 本の帯",None,13.37,None,"基板の外","DigiKey は 100 本の帯からしか買えない (1,337 円)。手持ちがあれば買わない。圧着工具が要る","DigiKey"),
 (False,"基板の外","PH のハウジング 2P","J12, J13, J14 に挿す側 + J14 の短絡プラグ",4,"JST PHR-2",None,16,None,"基板の外","短絡プラグは端子 2 本を 1 本の線でつないで作る (緊急停止を付けずに試す時)","DigiKey"),
 (False,"基板の外","PH のハウジング 3P","J9 (デバッグ UART) に挿す側",1,"JST PHR-3",None,18,None,"基板の外","使う時だけ","DigiKey"),
 (False,"基板の外","PH の端子","PH のハウジングに入れる (2P x 4 + 3P = 11 本, 残りは予備)",100,"JST SPH-002T-P0.5S (24〜30 AWG), 100 本の帯",None,6.74,None,"基板の外","DigiKey は 100 本の帯からしか買えない (674 円)。PH に合う圧着工具が要る","DigiKey"),
 (False,"基板の外","スイッチの線","押しボタン 2 つと緊急停止から統合基板へ (2 芯 x 3 本, 緊急停止は蓋を横に置ける 250 mm)",1,"AWG 24〜26 の線 (2 色) 約 2 m",None,200,None,"基板の外","値段は目安","その他の店"),
]
FIRST = 7
LAST = FIRST + len(ROWS) - 1
IMU_ROW = FIRST + [r[2] for r in ROWS].index("IMU モジュール (Qwiic)")

wb = Workbook()
ws = wb.active
ws.title = "部品表"
ws["B1"], ws["C1"] = "1 枚分の部品代 (目安, 円)", f"=SUM(I{FIRST}:I{LAST})"
ws["B2"], ws["C2"] = "手持ちを除くと (円)", f"=SUM(J{FIRST}:J{LAST})"
ws["B3"], ws["C3"] = "手持ちに印を付けた行", f"=COUNTIF(A{FIRST}:A{LAST},TRUE)"
ws["B4"] = ("単価は JLC で付ける物は JLC の値段 (1 ドル 160 円), 自分で付ける物は DigiKey の 1 個の値段 (2026 年 11 月)。"
            "JLC の組立費と送料, 2 枚分の材料費は「JLC 見積もり」のシートへ。A 列は TRUE = 手持ち, N 列 (購入先) を変えると行の色が変わる。"
            "顔パネルの部品はこの表に入れていない (あとで別の表にする)")
for r in range(1, 6):
    for c in range(1, 15):
        ws.cell(r, c).font = F(bold=(r <= 3 and c in (2, 3)))
ws["C1"].number_format = ws["C2"].number_format = "#,##0"
ws["B5"] = "購入先の色"; ws["B5"].font = F(bold=True)
for col, (label, key) in zip("CDEF", [("JLC (組立で付く)", "JLC"), ("DigiKey", "DigiKey"), ("手持ち", "手持ち"),
                                       ("その他の店", "その他の店")]):
    c = ws[f"{col}5"]; c.value = label
    fill, fc = COLORS[key]
    c.fill = FILL(fill); c.border = BOX; c.font = F(color=fc) if fc else F()
    c.alignment = Alignment(horizontal="center")

HEAD = ["手持ち", "ブロック", "部品", "何をする部品か", "数 (1 枚)", "型番・値", "形", "単価 (円)", "小計 (円)",
        "買う分 (円)", "LCSC (JLC で付ける物)", "誰が付けるか (JLC の区分)", "メモ", "購入先"]
for i, h in enumerate(HEAD, 1):
    c = ws.cell(6, i, h)
    c.font = F(bold=True); c.fill = FILL("F3F3F3"); c.border = BOX
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

for k, row in enumerate(ROWS):
    r = FIRST + k
    own, blk, part, role, qty, mpn, pkg, unit, lcsc, who, memo, src = row
    vals = [own, blk, part, role, qty, mpn, pkg, unit, f"=E{r}*H{r}", f"=IF(A{r},0,I{r})", lcsc, who, memo, src]
    for i, v in enumerate(vals, 1):
        c = ws.cell(r, i, v)
        c.font = F(); c.border = BOX
        c.alignment = Alignment(vertical="top", wrap_text=i in (3, 4, 6, 12, 13),
                                horizontal="center" if i in (1, 5, 7, 14) else None)
    for col in "HIJ":
        ws[f"{col}{r}"].number_format = "#,##0"
    if isinstance(unit, float): ws[f"H{r}"].number_format = "#,##0.00"
    ws[f"H{r}"].font = F(color="0000FF")     # 単価は手で入れた値
    ws[f"E{r}"].font = F(color="0000FF")

RNG = f"A{FIRST}:N{LAST}"
for key, (fill, fc) in COLORS.items():
    ws.conditional_formatting.add(RNG, FormulaRule(formula=[f'$N{FIRST}="{key}"'], fill=FILL(fill),
                                                   font=Font(color=fc) if fc else None, stopIfTrue=False))
dv = DataValidation(type="list", formula1='"JLC,DigiKey,手持ち,その他の店"', allow_blank=True)
dv.error, dv.errorTitle = "JLC, DigiKey, 手持ち, その他の店 のどれかにしてください", "購入先"
ws.add_data_validation(dv); dv.add(f"N{FIRST}:N{LAST}")
dvb = DataValidation(type="list", formula1='"TRUE,FALSE"', allow_blank=True)
ws.add_data_validation(dvb); dvb.add(f"A{FIRST}:A{LAST}")
ws.auto_filter.ref = f"A6:N{LAST}"
ws.freeze_panes = "A7"
for col, w in zip("ABCDEFGHIJKLMN", [8, 22, 26, 42, 8, 28, 14, 10, 10, 10, 18, 18, 40, 12]):
    ws.column_dimensions[col].width = w

# ------------------------------------------------------------------ ブロックの説明
wb2 = wb.create_sheet("ブロックの説明")
BLK = [["ブロック", "何をするか", "入る → 出る", "主な部品"],
 ["電源の入口","バッテリをつなぎ、電源を入れたり切ったりする。逆につないでも壊れない。入れている間は回生 (モータが発電した電流) がバッテリへ戻る","バッテリ → VSYS (基板の中の電池の線)","J1 XT60, Q1, Q2"],
 ["電源ボタン","後壁の押しボタン (J12) で入れる。入っている時に短く押すと Pi がシャットダウンして切れる。Pi が固まった時は 5 秒長押しで強制的に切れる","ボタン, Pi の GPIO17 → Q1, Q2 / ボタン → Pi の GPIO4","Q3, Q4, D3〜D6, C6, J12"],
 ["電流と電圧","電池の電圧と流れている電流を測る。電池の残量、異常な電流、回生の量が分かる","VSYS → Pi (I2C)","R3 2 mΩ, U1 INA226"],
 ["保護と分配","電圧の跳ね上がりを吸収し、MKS 2 枚と 5 V 系にそれぞれヒューズを付けて分ける","VSYS → 右脚 MKS, 左脚 MKS, 5 V 電源","D2, C3, F1〜F3, J2, J3"],
 ["緊急停止","蓋の緊急停止 (NC) を押すか線が抜けると MKS 2 枚の電源だけ切る。Pi 4 は動いたまま GPIO26 で状態を読む。Pi からは解除できない","VSYS → MKS 2 枚 (F1, F2 の前) / 緊急停止 → Pi の GPIO26","Q5, Q6, R20〜R24, J14"],
 ["5 V 電源","電池の 12〜17 V から 5 V 3 A を作る。電池が減り切ったら止まる","VSYS → Pi 4 (40 ピンの 2, 4 番), 顔パネル","U2 AP63301Q, L1"],
 ["USB (基板の外)","Pi 4 の USB-A から 2 枚の MKS の USB-B へ L 型の線で直接つなぐ。MKS の書き込みも Pi 4 からできる","Pi 4 ↔ 右脚 MKS, 左脚 MKS","USB の線 (A-B, L 型) x2"],
 ["コネクタ","Pi 4 (40 ピンのリボン線)、顔パネル、IMU、デバッグ用の UART、キャリブのボタンをつなぐ。v0.10 で SH をやめて全部 PH (2 mm) にした","キャリブのボタン → Pi の GPIO5","J4, J9, J10, J11, J13, LED"],
 ["基板の外","基板には載らないが一緒に要る物 (Pi 4 と棚, IMU、線、取付のスペーサ、押しボタン 2 つ、緊急停止)","-","Pi 4, 棚, リボン線, IMU モジュール, 押しボタン, 緊急停止, 各種の線"],
 ["顔パネル (あとで)","顔の表示。使う部品が決まってから基板と部品表を別に作る。統合基板とは J4 (PH 6P) でつなぐ","5 V, 3.3 V, I2C, INT","-"]]
for r, row in enumerate(BLK, 1):
    for c, v in enumerate(row, 1):
        cell = wb2.cell(r, c, v)
        cell.font = F(bold=(r == 1)); cell.border = BOX
        cell.alignment = Alignment(vertical="top", wrap_text=True)
        if r == 1: cell.fill = FILL("F3F3F3")
for col, w in zip("ABCD", [14, 60, 36, 26]):
    wb2.column_dimensions[col].width = w
wb2.freeze_panes = "A2"

# ------------------------------------------------------------------ FOC ドライバ改造
w4 = wb.create_sheet("FOC ドライバ改造")
FS = "'FOC ドライバ改造'"
w4["A1"] = "FOC ドライバ (MKS ESP32 FOC V1.0) の改造部品: 股関節側の電流検出抵抗を 2 mΩ に, D3 をジャンパ線でまたぐ"
w4["A1"].font = F(bold=True, size=11)
w4["A2"], w4["B2"] = "改造する MKS の枚数", 2
w4["A3"], w4["B3"] = "予備の MKS を買うか (0 か 1)", 0
w4["A4"] = "数は MKS 1 枚あたり。買う数 = MKS 1 枚あたり x (改造する枚数 + 予備の MKS) + 付け損ねの予備。黄色のセルを変えると数と値段が変わる"
for ref in ("A2", "A3", "A4"): w4[ref].font = F()
for ref in ("B2", "B3"):
    w4[ref].font = F(color="0000FF", bold=True); w4[ref].fill = FILL("FFFF00"); w4[ref].border = BOX
    w4[ref].alignment = Alignment(horizontal="center")
FH = ["部品", "何をする部品か", "数 (MKS 1 枚)", "付け損ねの予備", "買う数", "型番・値", "形", "単価 (円)", "小計 (円)", "メモ", "購入先"]
for i, h in enumerate(FH, 1):
    c = w4.cell(6, i, h); c.font = F(bold=True); c.fill = FILL("F3F3F3"); c.border = BOX
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
FROWS = [
 ["R20, R26 (J4 側) 電流検出抵抗 2 mΩ", "股関節 (J4, モータ 0) の 2 本を 10 mΩ から替え, 測れる範囲を ±3.3 A から ±16.5 A に広げる (増幅 50 倍の場合)",
  2, 6, "=C7*($B$2+$B$3)+D7", "Bourns CRF1206-FZ-R002ELF (2 mΩ 1% 1 W, 金属板)", "1206", "=IF(E7>=10,47,73)", "=E7*H7",
  "DigiKey は 10 個以上で 47 円, 1 個なら 73 円 (在庫 48,199)。250 mW の品は避ける。R20 = J4 の 1 番, R26 = J4 の 2 番 (回路図で確認。交換前にテスタの導通でも確認)。J5 (車輪) の R21, R27 は 10 mΩ のまま。図は mks_rework_v2.png。外した 10 mΩ は保管", "DigiKey"],
 ["D3 をまたぐジャンパ線", "逆接続保護の SS54 (D3) を短絡し, 回生を電池へ戻して母線が上がるのを防ぐ",
  1, 0, "=C8*($B$2+$B$3)+D8", "AWG20 のすずめっき線か被覆線 約 3 cm", "-", 0, "=E8*H8",
  "電池からの電流 (押し出し中 1 枚約 3.5 A) と回生が流れる。線を外せば元に戻る。逆接続保護は統合基板の Q1, Q2 が受け持つ", "手持ち"],
 ["予備の MKS ESP32 FOC V1.0", "改造と 12 A の試験で壊したときの替え。先に予備で試験すれば本番の 2 枚を傷めない",
  None, None, "=$B$3", "MKS ESP32 FOC V1.0", "-", 5500, "=E9*H9",
  "海外通販で約 26 ドル + 送料約 8 ドル (1 ドル 160 円で約 5,500 円), 届くまで約 2 週間。買うなら B3 を 1 に", "その他の店"],
]
for k, row in enumerate(FROWS):
    r = 7 + k
    for i, v in enumerate(row, 1):
        c = w4.cell(r, i, v); c.font = F(); c.border = BOX
        c.alignment = Alignment(vertical="top", wrap_text=i in (1, 2, 6, 10), horizontal="center" if i in (3, 4, 5, 7, 11) else None)
    for col in "HI": w4[f"{col}{r}"].number_format = "#,##0"
    for col in "CD": w4[f"{col}{r}"].font = F(color="0000FF")
w4["H8"].font = F(color="0000FF"); w4["H9"].font = F(color="0000FF")
w4["H7"].font = F()
w4["H10"], w4["I10"] = "合計", "=SUM(I7:I9)"
w4["H10"].font = F(bold=True); w4["I10"].font = F(bold=True); w4["I10"].number_format = "#,##0"; w4["I10"].border = BOX
for key, (fill, fc) in COLORS.items():
    w4.conditional_formatting.add("A7:K9", FormulaRule(formula=[f'$K7="{key}"'], fill=FILL(fill),
                                                    font=Font(color=fc) if fc else None, stopIfTrue=False))
dv2 = DataValidation(type="list", formula1='"JLC,DigiKey,手持ち,その他の店"', allow_blank=True)
w4.add_data_validation(dv2); dv2.add("K7:K9")
TOOLS = ["道具 (買わない。試験の前に持っているか確認)",
         "- ベンチ電源 (電流計付き, 15 A 程度まで): 電流検出の校正と 12 A のパルス試験",
         "- オシロスコープ: 母線 VC1 の電圧 (24 V を超えたら止める)",
         "- 温度計 (放射温度計か熱電対): FET の表面 (80 °C を超えたら止める)",
         "- テスタ: 5010 の線間抵抗 (1 A 流して電圧を読む), F2 の導通",
         "- はんだごて, フラックス, はんだ吸い取り線: 1206 の抵抗はこてで替えられる"]
for k, t in enumerate(TOOLS):
    c = w4.cell(12 + k, 1, t); c.font = F(bold=(k == 0))
for col, w in zip("ABCDEFGHIJK", [30, 44, 10, 10, 8, 30, 8, 9, 10, 52, 12]):
    w4.column_dimensions[col].width = w
w4.freeze_panes = "A7"

# ------------------------------------------------------------------ JLC 見積もり (材料費)
w3 = wb.create_sheet("JLC 見積もり")
P = "部品表"
S = f"{P}!I{FIRST}:I{LAST}"; N = f"{P}!N{FIRST}:N{LAST}"; B = f"{P}!B{FIRST}:B{LAST}"
FI, FK = f"{FS}!I7:I9", f"{FS}!K7:K9"
EST = [
 ["材料費 (統合基板 v0.7, Pi 4 用): 基板 2 枚分 (JLC が 2 枚とも組立, 自分で付ける部品も 2 枚分) + FOC ドライバ改造 + ロボット 1 台分の IMU, スイッチと線材 (2026 年 12 月)", None, None, None],
 ["1 ドル (円)", 160, None, "2026 年 11 月の目安"],
 [None, None, None, None],
 ["項目", "円", "ドル", "メモ"],
 ["JLC: 基板 5 枚 (2 層, 100 x 100 以下)", "=C5*$B$2", 2, "組立は 2 枚から。残りの 3 枚は部品なし"],
 ["JLC: ステンシル (組立に使う分)", "=C6*$B$2", 1.53, "JLC が組立に使う物で、組立の料金に含まれる。自分用のステンシルは要らない"],
 ["JLC: 組立の段取り", "=C7*$B$2", 8.18, "Economic PCBA"],
 ["JLC: 拡張部品の取付料", "=C8*$B$2", 6.14, "拡張部品 2 種 x 3.07 ドル: DMP4015SPSQ-13 (Q1, Q2, Q5) と INA226 (U1)。手付けが難しいので JLC に"],
 ["JLC: はんだ付けの点数", "=C9*$B$2", "=138*2*0.0016", "1 枚 138 点 x 2 枚 x 0.0016 ドル"],
 ["JLC: 付けてもらう部品 (基本 15 種, 推奨拡張 6 種, 拡張 2 種, 2 枚分)", "=C10*$B$2", 17.47, "最小注文数と付け損ねの予備を含む (在庫は 2026-11-29 の jlcparts のデータ)"],
 ["JLC: 送料", 2000, None, "1,500〜2,500 円の真ん中"],
 ["JLC の小計 (2 枚とも組立)", "=SUM(B5:B11)", None, None],
 ["DigiKey: 基板の部品 (2 枚分)", f'=2*SUMIFS({S},{N},"DigiKey",{B},"<>基板の外")', None, "部品表のオレンジの行 (基板の外を除く) の 1 枚分 x 2。数量割引で少し安くなることがある"],
 ["DigiKey: 基板の外 (1 台分)", f'=SUMIFS({S},{N},"DigiKey",{B},"基板の外")', None, "IMU と線 (PH-SH), 40 ピンのリボン線, 押しボタン x2, VH と PH のハウジングと端子 (端子は 100 本の帯)"],
 ["DigiKey: FOC ドライバ改造", f'=SUMIFS({FI},{FK},"DigiKey")', None, "2 mΩ の電流検出抵抗 (「FOC ドライバ改造」のシート)"],
 ["DigiKey の送料", "=IF(B13+B14+B15>=6000,0,2000)", None, '="商品代 6,000 円以上で無料 (今の商品代 "&TEXT(B13+B14+B15,"#,##0")&" 円)"'],
 ["その他の店 (1 台分)", f'=SUMIFS({S},{N},"その他の店")', None, "電源線, スイッチの線, 棚と押さえのインサートとねじ, IMU のスペーサ, Pi 4 のヒートシンク (目安)"],
 ["その他の店: FOC ドライバ改造", f'=SUMIFS({FI},{FK},"その他の店")', None, "予備の MKS (「FOC ドライバ改造」の B3 を 1 にすると入る)"],
 ["手持ち (XT60, ジャンパ線, Raspberry Pi 4, USB の線, 緊急停止, 棚と押さえの材料)", 0, None, "2 枚作るなら XT60 が 2 個要る。Pi 4 が手持ちに無い時は部品表の A 列と N 列を変えると合計に入る"],
 ["合計", "=B12+SUM(B13:B19)", None, "基板 2 枚分 + FOC ドライバ改造 + ロボット 1 台分の IMU と線材"],
 [None, None, None, None],
 ["2 枚について", None, None, "JLC は 2 枚とも組立 (チップ部品)。自分で付ける部品も 2 枚分買う。IMU と線材は 1 台分"],
 ["線材も 2 台分にすると", None, None, f'="IMU 以外の基板の外の物も 2 台分にすると +"&TEXT(B14-{P}!I{IMU_ROW}+B17,"#,##0")&" 円"'],
]
TOT = 20
for r, row in enumerate(EST, 1):
    for c, v in enumerate(row, 1):
        cell = w3.cell(r, c, v)
        cell.font = F(bold=(r in (1, 4, 12, TOT)))
        cell.alignment = Alignment(vertical="top", wrap_text=(c == 4))
        if 4 <= r <= TOT: cell.border = BOX
for c in "ABCD": w3[f"{c}4"].fill = FILL("F3F3F3")
for r in range(5, TOT + 1): w3[f"B{r}"].number_format = "#,##0"
for r in range(5, 11): w3[f"C{r}"].number_format = "0.00"
for ref in ("B2", "C5", "C6", "C7", "C8", "C10", "B11", "B19"):   # 手で入れた値
    w3[ref].font = F(color="0000FF")
w3["B2"].fill = FILL("FFFF00")
for ref in ("B13", "B14", "B15", "B17", "B18"): w3[ref].font = F(color="008000")  # 他のシートから
w3[f"B{TOT}"].fill = FILL("F3F3F3"); w3[f"A{TOT}"].fill = FILL("F3F3F3")
w3[f"B{TOT}"].font = F(bold=True)
for col, w in zip("ABCD", [52, 12, 8, 70]): w3.column_dimensions[col].width = w
w3.freeze_panes = "A5"

# ------------------------------------------------------------------ DigiKey 注文 (取り込み用)
# 部品表の DigiKey の行と FOC ドライバ改造の 2 mΩ を, DigiKey の品番で並べる (2026-12-03 に digikey.jp で確認)。
# 数: 基板の部品は 1 枚分 x 2 枚, 基板の外は 1 台分, 2 mΩ は 10 個 (10 個以上の値段)
BOARDS = 2
DK = {  # 部品表の「部品」 → (Customer Reference, メーカー, メーカー品番, DigiKey 品番)
 "R3 シャント抵抗 2 mΩ": ("WALTER IB R3", "Bourns Inc.", "CRE2512-FZ-R002E-3", "CRE2512-FZ-R002E-3CT-ND"),
 "F1, F2 ヒューズ 10 A": ("WALTER IB F1 F2", "Eaton - Electronics Division", "TR1-2410FA10-R", "283-TR1-2410FA10-RCT-ND"),
 "J2, J3 JST VH 2P (縦型)": ("WALTER IB J2 J3", "JST Sales America Inc.", "B2P-VH(LF)(SN)", "455-1639-ND"),
 "F3 ヒューズ 2 A": ("WALTER IB F3", "Littelfuse Inc.", "0466002.NR", "F1457CT-ND"),
 "U2 降圧 IC": ("WALTER IB U2", "Diodes Incorporated", "AP63301QWU-7", "31-AP63301QWU-7CT-ND"),
 "L1 コイル 6.8µ": ("WALTER IB L1", "Bourns Inc.", "SRN6045TA-6R8M", "SRN6045TA-6R8MCT-ND"),
 "J4 JST PH 6P (縦型)": ("WALTER IB J4", "JST Sales America Inc.", "B6B-PH-K-S(LF)(SN)", "455-1708-ND"),
 "J9 JST PH 3P (縦型)": ("WALTER IB J9", "JST Sales America Inc.", "B3B-PH-K-S(LF)(SN)", "455-1705-ND"),
 "J11 JST PH 4P (縦型)": ("WALTER IB J11", "JST Sales America Inc.", "B4B-PH-K-S(LF)(SN)", "455-1706-ND"),
 "J12, J13, J14 JST PH 2P (縦型)": ("WALTER IB J12 J13 J14", "JST Sales America Inc.", "B2B-PH-K-S(LF)(SN)", "455-1704-ND"),
 "J10 2x20 箱型ヘッダ": ("WALTER IB J10", "On Shore Technology Inc.", "302-S401", "ED10529-ND"),
 "40 ピンのリボン線": ("WALTER Pi4-IB ribbon", "Adafruit Industries LLC", "1988", "1528-2235-ND"),
 "IMU モジュール (Qwiic)": ("WALTER IMU", "Adafruit Industries LLC", "4692", "1528-4692-ND"),
 "IMU の線 (PH 4P ↔ SH 4P)": ("WALTER IMU cable", "Adafruit Industries LLC", "4424", "1528-4424-ND"),
 "押しボタン (電源, キャリブ)": ("WALTER rear buttons", "E-Switch", "PS1024ABLK", "EG2011-ND"),
 "PH のハウジング 2P": ("WALTER switch cables", "JST Sales America Inc.", "PHR-2", "455-1165-ND"),
 "PH のハウジング 3P": ("WALTER debug UART cable", "JST Sales America Inc.", "PHR-3", "455-1126-ND"),
 "PH の端子": ("WALTER PH contacts", "JST Sales America Inc.", "SPH-002T-P0.5S", "455-1127-100-ND"),
 "VH のハウジング 2P": ("WALTER IB-MKS power cable", "JST Sales America Inc.", "VHR-2N", "455-VHR-2N-ND"),
 "VH の端子": ("WALTER IB-MKS power cable", "JST Sales America Inc.", "SVH-21T-P1.1", "455-1133-100-ND"),
}
DK_NOTE = {
 "U2 降圧 IC": "AP63300WU-7 (入荷待ち) の代わり。在庫 161 (2026-12-03)",
 "VH の端子": "100 本の帯 (1,337 円)。手持ちがあればカートでこの品の数を 0 にする",
 "PH の端子": "100 本の帯 (674 円)",
 "PH のハウジング 2P": "1 個は J14 の短絡プラグ用",
}
dk_rows = []
for row in ROWS:
    if row[-1] != "DigiKey": continue
    assert row[2] in DK, row[2]
    ref, mfr, mpn, dkpn = DK[row[2]]
    n = row[4] * (1 if row[1] == "基板の外" else BOARDS)
    dk_rows.append([dkpn, n, ref, mfr, mpn, row[2], DK_NOTE.get(row[2], "")])
assert len(dk_rows) == len(DK), "部品表の DigiKey の行と DK の対応がずれている"
dk_rows.append(["CRF1206-FZ-R002ELFCT-ND", 10, "WALTER MKS R20 R26 (J4)", "Bourns Inc.", "CRF1206-FZ-R002ELF",
                "MKS の電流検出抵抗 2 mΩ (FOC ドライバ改造)", "2 枚で 4 個使う。10 個以上の値段になるので 10 個"])
DK_HEAD = ["Part Number", "Quantity", "Customer Reference", "Manufacturer", "Manufacturer Part Number"]
csv_out = "/home/claude/twr/xlsx/twr_hw_v0.10_digikey.csv"
with open(csv_out, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(DK_HEAD)
    for r_ in dk_rows: w.writerow(r_[:5])
print("saved", csv_out, len(dk_rows), "行")

w5 = wb.create_sheet("DigiKey 注文")
w5["A1"] = "DigiKey に取り込む表 (twr_hw_v0.10_digikey.csv と同じ中身。在庫は 2026-12-03 に確認, 入荷待ちの品は無し)"; w5["A1"].font = F(bold=True, size=12)
w5["A2"] = ("DigiKey のカートの下の「ファイルをアップロード」か myLists に CSV を入れ, Part Number → 品番, Quantity → 数量, "
            "Customer Reference → 顧客参照 に対応させる。数は基板 2 枚分 + ロボット 1 台分の基板の外 + MKS の改造")
w5["A2"].font = F(); w5["A2"].alignment = Alignment(wrap_text=True, vertical="top"); w5.merge_cells("A2:G2")
w5.row_dimensions[2].height = 30
H5 = DK_HEAD + ["部品", "メモ"]
for i, h in enumerate(H5, 1):
    c = w5.cell(4, i, h); c.font = F(bold=True); c.fill = FILL("F3F3F3"); c.border = BOX
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
for k, r_ in enumerate(dk_rows):
    for i, v in enumerate(r_, 1):
        c = w5.cell(5 + k, i, v); c.font = F(); c.border = BOX
        c.alignment = Alignment(vertical="top", wrap_text=i in (6, 7), horizontal="center" if i == 2 else None)
        if i == 7 and v: c.font = F(color="C00000")
    w5.cell(5 + k, 2).font = F(color="0000FF")
for col, wd in zip("ABCDEFG", [28, 9, 26, 26, 22, 32, 46]):
    w5.column_dimensions[col].width = wd
w5.freeze_panes = "A5"

out = "/home/claude/twr/xlsx/twr_hw_v0.10_bom.xlsx"
wb.save(out); print("saved", out)
