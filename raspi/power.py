"""電源ボタン (J12) を見て, 押されたら Pi 4 を正しく落とす。systemd/twin-power.service から root で動かす。

統合基板のラッチ回路 (ブロック 2):
  - 切れている時に短く押す → 電源が入る (Pi 4 が起動する)
  - 入っている時に押す → GPIO4 (PWR_BTN) が 1 になる → ここで検出して shutdown
  - Pi 4 が止まると, config.txt の gpio-poweroff が GPIO17 (PWR_KILL) を 1 にして電源を切る
  - 5 秒押し続けると (Pi が固まっていても) 回路だけで切れる
起動の時はボタンを押して電源を入れるので, 起動直後は押されたままのことがある。
一度離された (0 が 1 秒続いた) のを見てから監視を始める。
"""
import subprocess
import time

PIN = 4


def main():
    from gpiozero import DigitalInputDevice
    btn = DigitalInputDevice(PIN, pull_up=False)  # 基板の 100k / 22k で決まる (押すと約 2 V)
    t_low = None
    while True:  # 離されるのを待つ
        if not btn.value:
            t_low = t_low or time.monotonic()
            if time.monotonic() - t_low > 1.0:
                break
        else:
            t_low = None
        time.sleep(0.05)
    print("[power] 電源ボタンを見ている", flush=True)
    t_high = None
    while True:
        if btn.value:
            t_high = t_high or time.monotonic()
            if time.monotonic() - t_high > 0.1:
                print("[power] 電源ボタン: shutdown", flush=True)
                subprocess.call(["systemctl", "poweroff"])
                return
        else:
            t_high = None
        time.sleep(0.02)


if __name__ == "__main__":
    main()
