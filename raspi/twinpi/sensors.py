"""I2C のセンサ: IMU (LSM6DSO32, 0x6A) と電池の電圧・電流 (INA226, 0x40)。統合基板の J11 と U1。"""
from __future__ import annotations

import struct
import time

import numpy as np

G = 9.80665


class LSM6DSO32:
    """Adafruit 4692。加速度 ±8 g, ジャイロ ±1000 dps, どちらも 416 Hz で出力 (内部のフィルタ込み)。"""
    WHO_AM_I, WHO = 0x0F, 0x6C
    CTRL1_XL, CTRL2_G, CTRL3_C, CTRL4_C, CTRL6_C, CTRL8_XL = 0x10, 0x11, 0x12, 0x13, 0x15, 0x17
    OUTX_L_G = 0x22  # ここから 12 バイト: ジャイロ x, y, z, 加速度 x, y, z (各 int16)
    # 感度 (データシート): ±8 g → 0.244 mg/LSB (DSO32 は ±4/8/16/32 g), ±1000 dps → 35 mdps/LSB
    ACC_LSB = 0.244e-3 * G
    GYRO_LSB = np.deg2rad(35e-3)

    def __init__(self, bus=1, addr=0x6A):
        from smbus2 import SMBus
        self.bus = SMBus(bus)
        self.addr = addr
        who = self.bus.read_byte_data(addr, self.WHO_AM_I)
        if who != self.WHO:
            raise RuntimeError(f"IMU の WHO_AM_I が 0x{who:02x} (0x{self.WHO:02x} のはず)。線と I2C のアドレスを確かめる")
        self.bus.write_byte_data(addr, self.CTRL3_C, 0x01)  # ソフトリセット
        time.sleep(0.05)
        self.bus.write_byte_data(addr, self.CTRL3_C, 0x44)  # BDU (上下のバイトがずれない), アドレス自動加算
        self.bus.write_byte_data(addr, self.CTRL1_XL, 0x68)  # 416 Hz, ±8 g
        self.bus.write_byte_data(addr, self.CTRL2_G, 0x68)   # 416 Hz, ±1000 dps
        self.bus.write_byte_data(addr, self.CTRL4_C, 0x02)   # ジャイロの LPF1 を使う
        self.bus.write_byte_data(addr, self.CTRL6_C, 0x02)   # LPF1 の帯域 (416 Hz で約 100 Hz)
        self.bus.write_byte_data(addr, self.CTRL8_XL, 0x00)  # 加速度は ODR/2 の帯域
        time.sleep(0.05)

    def read(self):
        """(gyro rad/s, acc m/s²) をセンサの座標で。"""
        d = bytes(self.bus.read_i2c_block_data(self.addr, self.OUTX_L_G, 12))
        v = struct.unpack("<6h", d)
        gyro = np.array(v[0:3], dtype=np.float64) * self.GYRO_LSB
        acc = np.array(v[3:6], dtype=np.float64) * self.ACC_LSB
        return gyro, acc

    def close(self):
        self.bus.close()


class INA226:
    """電池の電圧 (VSYS) と電流。シャントは R3 = 2 mΩ。"""
    CONFIG, SHUNT, BUS, MANUF = 0x00, 0x01, 0x02, 0xFE

    def __init__(self, bus=1, addr=0x40, shunt_ohm=0.002):
        from smbus2 import SMBus
        self.bus = SMBus(bus)
        self.addr = addr
        self.shunt = shunt_ohm
        if self._read(self.MANUF) != 0x5449:  # "TI"
            raise RuntimeError("INA226 が見つからない")
        # 平均 16 回, 変換 1.1 ms, シャントとバスを連続で測る
        self._write(self.CONFIG, 0x4000 | (0b010 << 9) | (0b100 << 6) | (0b100 << 3) | 0b111)

    def _read(self, reg):
        d = self.bus.read_i2c_block_data(self.addr, reg, 2)
        return (d[0] << 8) | d[1]

    def _write(self, reg, val):
        self.bus.write_i2c_block_data(self.addr, reg, [(val >> 8) & 0xFF, val & 0xFF])

    def read(self):
        """(電圧 V, 電流 A)。"""
        v = self._read(self.BUS) * 1.25e-3
        s = self._read(self.SHUNT)
        s = s - 0x10000 if s & 0x8000 else s
        return v, s * 2.5e-6 / self.shunt

    def close(self):
        self.bus.close()
