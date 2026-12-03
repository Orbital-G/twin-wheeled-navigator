# raspi — Raspberry Pi 4 で動かすコード

これから作る。予定:

- 学習した方策 (`learning/results/<exp>/policy.pt`) を 100 Hz で動かす
- IMU を読む (統合基板の J11, I2C)
- MKS ESP32 FOC x2 と USB で通信する (股関節 = モータ 0, 車輪 = モータ 1)
- 緊急停止 (GPIO26) とキャリブレーションのボタン (GPIO5) を見る。緊急停止を解除しても, キャリブのボタンか PC からの指示があるまで再開しない

ピンの割り当てと配線は [`../electronics/integrated_board/README.md`](../electronics/integrated_board/README.md)。
