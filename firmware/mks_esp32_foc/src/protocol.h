// Pi と MKS ESP32 FOC の間の通信。Pi 側の定義は raspi/twinpi/protocol.py。**両方を同時に直すこと**。
//
// フレーム: 0xA5 0x5A | type (u8) | len (u8) | payload | crc16 (u16, type から payload まで)
// リトルエンディアン。CRC-16/CCITT-FALSE (0x1021, 初期値 0xFFFF)。
// モータ 0 = 股関節 (J4, 5010 + 5:1), モータ 1 = 車輪 (J5, GM3506)。
// 角度・角速度・トルクは「関節側」。sign, gear, zero は Pi から CONFIG で受け取る。
#pragma once
#include <stdint.h>

#define PROTOCOL_VERSION 2
#define FW_VERSION 8   // 3: エンコーダを AS5048A (SPI) に / 4: 2 個で CLK と MISO を共有する配線 (ENC_SHARED_BUS) を既定に / 5: 股関節の原点合わせの電圧を 0.6 V に / 6: MKS V2.0 (EN は IO12 共通, 電圧は IO13) を既定に / 7: 股関節の原点合わせを 0.9 V に / 8: 電圧の読みをやめる (モータ ON で止まった), エンコーダの飛んだ値を捨てる, SPI 500 kHz

enum : uint8_t {
  T_HELLO = 0x01,
  T_CONFIG = 0x02,
  T_COMMAND = 0x03,
  T_SET_SIDE = 0x04,
  T_REBOOT = 0x05,
  T_CLEAR_ALIGN = 0x06,  // 保存したモータの電気角の原点を消す (次の起動で測り直す)
  T_INFO = 0x81,
  T_STATE = 0x82,
  T_LOG = 0x83,
};

enum : uint8_t { MODE_OFF = 0, MODE_PD = 1, MODE_TORQUE = 2 };

enum : uint8_t {
  F_CONFIGURED = 1 << 0,
  F_ENABLED = 1 << 1,
  F_WATCHDOG = 1 << 2,
  F_SENSOR_ERR = 1 << 3,
  F_DRIVER_ERR = 1 << 4,
  F_OVERCURRENT = 1 << 5,
  F_NO_POWER = 1 << 6,
};

#pragma pack(push, 1)
struct MotorConfig {   // 34 バイト
  uint8_t mode;
  int8_t sign;
  float gear, kt, i_max, tau_max, zero, win_lo, vel_tf;
  float sensor_gear;   // センサの回転 / 関節の回転 (v2)。股関節は v0.14 からセンサが出力側なので 1, 車輪も 1
};
struct ConfigPayload {
  MotorConfig m[2];
  uint16_t stream_hz, watchdog_ms;
};
struct MotorCommand {
  float target, kp, kd, tau_ff;
};
struct CommandPayload {
  uint16_t seq;
  uint8_t enable;
  MotorCommand m[2];
};
struct InfoPayload {
  uint16_t protocol, fw_version;
  char side;
  uint32_t boot_id;
  uint8_t flags;
};
struct MotorState {
  float q, dq, raw, iq, tau;
};
struct StatePayload {
  uint16_t seq_echo;
  uint32_t boot_id, t_us;
  uint8_t flags;
  float vbus;
  MotorState m[2];
};
#pragma pack(pop)

static_assert(sizeof(MotorConfig) == 34, "MotorConfig");
static_assert(sizeof(CommandPayload) == 35, "CommandPayload");
static_assert(sizeof(StatePayload) == 55, "StatePayload");

static inline uint16_t crc16(const uint8_t *d, size_t n) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < n; i++) {
    crc ^= (uint16_t)d[i] << 8;
    for (int b = 0; b < 8; b++) crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1;
  }
  return crc;
}
