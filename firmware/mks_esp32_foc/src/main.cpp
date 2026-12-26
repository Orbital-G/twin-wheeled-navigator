// TWIN: MKS ESP32 FOC (片脚 = 股関節 + 車輪) のファームウェア。SimpleFOC で 2 つのモータを電流 (トルク) で動かす。
//
// Pi (raspi/) とは USB シリアル (921600 bps) で protocol.h の形でやり取りする:
//   Pi → MKS: CONFIG (起動のたび), COMMAND (100 Hz)
//   MKS → Pi: STATE (stream_hz, 既定 250 Hz)
// 股関節は MKS の中で PD を 1 kHz で回す (目標角と kp, kd は Pi から)。車輪はトルクをそのまま出す。
// 指令が watchdog_ms 来なければモータを切る。
//
// **「仮」の値は実機で確かめる** (firmware/mks_esp32_foc/README.md)。
#include <Arduino.h>
#include <Preferences.h>
#include <SimpleFOC.h>
#include <esp_random.h>

#include "as5048a.h"
#include "protocol.h"

// ---------------------------------------------------------------- ボード (MKS-ESP32FOC V2.0 / V1.0) PWM と電流は MKS の例のピン
// MKS_V2 1 (既定, FW v6 から): V2.0。0: V1.0
//   V2.0 の IO12 は 2 つのモータのゲート駆動 12 V (U3) の ON/OFF。片方の disable で両方止まらないよう,
//   SimpleFOC には EN を渡さず, 起動時に High にしたままにする (止める時は PWM 0 = 下側 ON, V1.0 と同じ)
//   V2.0 は電源電圧を IO13 で測れる (1 k / 7.5 k の分圧, 8.5 倍)
//   V1.0 の EN はどこにもつながっていない (EG2133 に EN が無い)。SimpleFOC に渡すだけ
#ifndef MKS_V2
#define MKS_V2 1
#endif
#define M0_PWM_A 32
#define M0_PWM_B 33
#define M0_PWM_C 25
#define M1_PWM_A 26
#define M1_PWM_B 27
#define M1_PWM_C 14
#if MKS_V2
#define GATE_EN 12           // V2.0: ゲート駆動 12 V の EN (両モータ共通)
#define VBUS_ADC 13          // V2.0: VIN_MEA
#define VBUS_DIV 8.5f
#define M0_EN NOT_SET
#define M1_EN NOT_SET
#else
#define M0_EN 22
#define M1_EN 12
#endif
// エンコーダ AS5048A (SPI)。MOSI はどちらの配線でもセンサの側で 3.3V につなぐ。
// ENC_SHARED_BUS 1 (既定, 実機の配線): 2 個で CLK と MISO を共有する
//   端子 J1 の SCL_0 (IO18) → 両方の CLK,  SDA_0 (IO19) → 両方の MISO,  3.3V / GND → 両方
//   端子 J2 の SCL_1 (IO5) → 股関節の CSn,  SDA_1 (IO23) → 車輪の CSn
// ENC_SHARED_BUS 0: 1 個に 1 つの端子。J1 (ENCODER_0) / J2 (ENCODER_1) の SCL → CLK, SDA → MISO, I → CSn
// ESP32 の MOSI にはボードのどこにもつながっていないピン (IO4, IO21) を渡す
#ifndef ENC_SHARED_BUS
#define ENC_SHARED_BUS 1
#endif
#define ENC_BUS_CLK 18      // 共有の時: SCL_0
#define ENC_BUS_MISO 19     // 共有の時: SDA_0
#define ENC_BUS_MOSI 4      // 共有の時: 未接続
#define M0_ENC_BUS_CS 5     // 共有の時: SCL_1 (股関節)
#define M1_ENC_BUS_CS 23    // 共有の時: SDA_1 (車輪)
#define M0_ENC_CLK 18   // SCL_0
#define M0_ENC_MISO 19  // SDA_0
#define M0_ENC_CS 15    // I_0
#define M0_ENC_MOSI 4   // 未接続
#define M1_ENC_CLK 5    // SCL_1
#define M1_ENC_MISO 23  // SDA_1
#define M1_ENC_CS 13    // I_1
#define M1_ENC_MOSI 21  // 未接続
#define ENC_SPI_HZ 500000   // AS5048A は 10 MHz まで。線が長く, モータを回すと雑音が乗るので遅めにしておく
#define ENC_BAD_STREAK 20   // 続けてこの回数読めなければセンサの故障とする
#define M0_ADC_A 39  // 電流 (INA181, 50 倍)
#define M0_ADC_B 36
#define M1_ADC_A 35
#define M1_ADC_B 34

// ---------------------------------------------------------------- モータ 仮
#define SUPPLY_V 16.0f       // 4S
// 股関節の AS5048 は v0.14 から減速機の出力側 (股のピンの先の磁石)。SimpleFOC はセンサ 1 回転あたりの
// 電気角の周回で整流するので, 5010 の極対数 7 x 減速比 5 = 35。減速機のガタは電気角で 35 倍に効く (実物で確かめる)
#define M0_MOTOR_POLE_PAIRS 7  // 5010 (12N14P)
#define M0_GEAR_TO_SENSOR 5    // モータの回転 / センサの回転 (センサがモータ軸なら 1)
#define M0_POLE_PAIRS (M0_MOTOR_POLE_PAIRS * M0_GEAR_TO_SENSOR)
#define M1_POLE_PAIRS 11     // GM3506 (24N22P)
// シャント (電流 = ADC の電圧 / (シャント x 50))。基板の印字 R010 = 0.010, R006 = 0.006
#ifndef M0_SHUNT
#if MKS_V2
#define M0_SHUNT 0.010f      // V2.0 はそのまま (INA240A2, 両方向。測れるのは約 ±3.3 A)
#else
#define M0_SHUNT 0.002f      // V1.0 の股関節の J4 は R20, R26 を 2 mΩ に替えた
#endif
#endif
#ifndef M1_SHUNT
#define M1_SHUNT 0.010f
#endif
#define CS_GAIN 50.0f
#define M0_VOLTAGE_LIMIT 12.0f
#define M1_VOLTAGE_LIMIT 10.0f
#define M0_PHASE_R 0.15f     // Ω (電圧で動かす時だけ使う)
#define M1_PHASE_R 5.6f
// 電気角の原点を測る時 (最初の起動) と電流センサの向きを調べる時にかける電圧。
// 5010 は相抵抗が約 0.15 Ω なので 2 V だと相に 10 A 前後流れ, MKS (1 相 6 A まで) を壊すおそれがある
#define M0_ALIGN_V 0.9f      // 股関節: 約 3.6 A (0.6 V では減速機の摩擦とガタに負けて原点合わせ・電流センサの合わせ込みに失敗した。MKS V2.0 は 1 相 6 A まで)
#define M1_ALIGN_V 2.0f      // 車輪 (GM3506, 約 3 Ω): 1 A 以下
// 電流を測らずに電圧で動かす時は 1 (電流センサの調整が済むまでの逃げ道)
#ifndef TORQUE_BY_VOLTAGE
#define TORQUE_BY_VOLTAGE 0
#endif

#define PD_PERIOD_US 1000

BLDCMotor motor[2] = {BLDCMotor(M0_POLE_PAIRS), BLDCMotor(M1_POLE_PAIRS)};
BLDCDriver3PWM driver[2] = {BLDCDriver3PWM(M0_PWM_A, M0_PWM_B, M0_PWM_C, M0_EN),
                            BLDCDriver3PWM(M1_PWM_A, M1_PWM_B, M1_PWM_C, M1_EN)};
#if ENC_SHARED_BUS
SPIClass enc_spi(VSPI);
AS5048A sensor[2] = {AS5048A(&enc_spi, M0_ENC_BUS_CS, ENC_SPI_HZ), AS5048A(&enc_spi, M1_ENC_BUS_CS, ENC_SPI_HZ)};
#else
AS5048A sensor[2] = {AS5048A(VSPI, M0_ENC_CLK, M0_ENC_MISO, M0_ENC_MOSI, M0_ENC_CS, ENC_SPI_HZ),
                     AS5048A(HSPI, M1_ENC_CLK, M1_ENC_MISO, M1_ENC_MOSI, M1_ENC_CS, ENC_SPI_HZ)};
#endif
InlineCurrentSense cs[2] = {InlineCurrentSense(M0_SHUNT, CS_GAIN, M0_ADC_A, M0_ADC_B),
                            InlineCurrentSense(M1_SHUNT, CS_GAIN, M1_ADC_A, M1_ADC_B)};
Preferences prefs;

// ---------------------------------------------------------------- 状態
static ConfigPayload cfg;
static bool configured = false;
static CommandPayload cmd;
static uint32_t t_cmd_ms = 0;
static uint8_t flags = 0;
static uint8_t enabled_mask = 0;
static uint32_t boot_id = 0;
static char side = '?';
static float q0[2], theta0[2], q[2], dq[2], tau_out[2];
static float theta_prev[2];
static uint32_t t_prev_us = 0, t_stream_us = 0, t_pd_us = 0;
static bool driver_ok[2] = {false, false};

static void send_frame(uint8_t type, const void *payload, uint8_t len) {
  uint8_t buf[4 + 255 + 2];
  buf[0] = 0xA5;
  buf[1] = 0x5A;
  buf[2] = type;
  buf[3] = len;
  memcpy(buf + 4, payload, len);
  uint16_t c = crc16(buf + 2, 2 + len);
  buf[4 + len] = c & 0xFF;
  buf[5 + len] = c >> 8;
  Serial.write(buf, 6 + len);
}

static void log_msg(const char *s) { send_frame(T_LOG, s, strnlen(s, 200)); }

static void send_info() {
  InfoPayload p{PROTOCOL_VERSION, FW_VERSION, side, boot_id, flags};
  send_frame(T_INFO, &p, sizeof(p));
}

// ---------------------------------------------------------------- 角度
static inline float wrap_pos(float x, float w) {  // [0, w)
  float r = fmodf(x, w);
  return r < 0 ? r + w : r;
}

static void apply_config() {
  for (int i = 0; i < 2; i++) {
    const MotorConfig &m = cfg.m[i];
    sensor[i].update();
    float raw = sensor[i].getMechanicalAngle();  // 0〜2π
    // 関節角 = センサの角度 / sensor_gear。sensor_gear > 1 (センサがモータ軸) の時は何回転目かが分からないので
    // 窓 [win_lo, win_lo + 2π/sensor_gear) の中の値を選ぶ。センサが出力側 (sensor_gear = 1) なら窓は 1 周
    float width = 2.0f * PI / m.sensor_gear;
    float qa = m.sign * (raw - m.zero) / m.sensor_gear;
    q0[i] = m.win_lo + wrap_pos(qa - m.win_lo, width);
    theta0[i] = sensor[i].getAngle();                   // あとは連続した角度で追う
    theta_prev[i] = theta0[i];
    dq[i] = 0;
    motor[i].current_limit = m.i_max;
  }
  configured = true;
  flags |= F_CONFIGURED;
  flags &= ~(F_SENSOR_ERR | F_WATCHDOG);
}

static void set_enabled(uint8_t mask) {
  for (int i = 0; i < 2; i++) {
    bool want = (mask >> i) & 1;
    bool now = (enabled_mask >> i) & 1;
    if (want && !now && driver_ok[i]) motor[i].enable();
    if (!want && now) {
      motor[i].target = 0;
      motor[i].disable();
    }
  }
  enabled_mask = mask;
  for (int i = 0; i < 2; i++)
    if (!driver_ok[i]) enabled_mask &= ~(1 << i);
  if (enabled_mask)
    flags |= F_ENABLED;
  else
    flags &= ~F_ENABLED;
}

// ---------------------------------------------------------------- 受信
static uint8_t rx[300];
static size_t rx_n = 0;

static void handle(uint8_t type, const uint8_t *p, uint8_t len) {
  switch (type) {
    case T_HELLO:
      send_info();
      break;
    case T_CONFIG:
      if (len == sizeof(ConfigPayload)) {
        set_enabled(0);
        memcpy(&cfg, p, sizeof(cfg));
        apply_config();
      }
      break;
    case T_COMMAND:
      if (len == sizeof(CommandPayload)) {
        memcpy(&cmd, p, sizeof(cmd));
        t_cmd_ms = millis();
        flags &= ~F_WATCHDOG;
        set_enabled(configured ? (cmd.enable & 0x3) : 0);
      }
      break;
    case T_SET_SIDE:
      if (len >= 1 && (p[0] == 'R' || p[0] == 'L')) {
        side = (char)p[0];
        prefs.putChar("side", side);
        send_info();
      }
      break;
    case T_REBOOT:
      set_enabled(0);
      delay(20);
      ESP.restart();
      break;
    case T_CLEAR_ALIGN:
      prefs.remove("zea0");
      prefs.remove("zea1");
      prefs.remove("dir0");
      prefs.remove("dir1");
      log_msg("align cleared; reboot to re-align");
      break;
  }
}

static void poll_serial() {
  while (Serial.available()) {
    if (rx_n >= sizeof(rx)) rx_n = 0;
    rx[rx_n++] = Serial.read();
    // フレームを探す
    while (rx_n >= 2 && !(rx[0] == 0xA5 && rx[1] == 0x5A)) {
      memmove(rx, rx + 1, --rx_n);
    }
    if (rx_n < 4) continue;
    uint8_t len = rx[3];
    size_t total = 6 + len;
    if (rx_n < total) continue;
    uint16_t c = rx[4 + len] | (rx[5 + len] << 8);
    if (c == crc16(rx + 2, 2 + len)) handle(rx[2], rx + 4, len);
    memmove(rx, rx + total, rx_n - total);
    rx_n -= total;
  }
}

// ---------------------------------------------------------------- 起動
static void init_motor(int i, float vlimit, float phase_r, float align_v) {
  sensor[i].init();
  if (sensor[i].bad_streak) flags |= F_SENSOR_ERR;
  motor[i].linkSensor(&sensor[i]);
  driver[i].voltage_power_supply = SUPPLY_V;
  driver[i].init();
  motor[i].linkDriver(&driver[i]);
  cs[i].linkDriver(&driver[i]);
  motor[i].voltage_sensor_align = align_v;
  motor[i].voltage_limit = vlimit;
  motor[i].phase_resistance = phase_r;
  motor[i].controller = MotionControlType::torque;
#if TORQUE_BY_VOLTAGE
  motor[i].torque_controller = TorqueControlType::voltage;  // 電流 = 電圧 / 相抵抗 として出す
#else
  motor[i].torque_controller = TorqueControlType::foc_current;
  motor[i].PID_current_q.P = motor[i].PID_current_d.P = (i == 0) ? 0.5f : 3.0f;  // 仮
  motor[i].PID_current_q.I = motor[i].PID_current_d.I = (i == 0) ? 50.0f : 300.0f;
  motor[i].LPF_current_q.Tf = motor[i].LPF_current_d.Tf = 0.002f;
#endif
  motor[i].init();
  cs[i].init();
  motor[i].linkCurrentSense(&cs[i]);
  // 電気角の原点は一度測ったら保存し, 次からはモータを動かさずに起動する (立った姿勢でも起動できるように)
  char kz[6], kd[6];
  snprintf(kz, sizeof(kz), "zea%d", i);
  snprintf(kd, sizeof(kd), "dir%d", i);
  if (prefs.isKey(kz)) {
    motor[i].zero_electric_angle = prefs.getFloat(kz);
    motor[i].sensor_direction = prefs.getChar(kd) > 0 ? Direction::CW : Direction::CCW;
  }
  driver_ok[i] = motor[i].initFOC() == 1;
  if (driver_ok[i] && !prefs.isKey(kz)) {
    prefs.putFloat(kz, motor[i].zero_electric_angle);
    prefs.putChar(kd, motor[i].sensor_direction == Direction::CW ? 1 : -1);
  }
  motor[i].disable();
  if (!driver_ok[i]) flags |= F_DRIVER_ERR;
}

void setup() {
  Serial.setRxBufferSize(1024);
  Serial.begin(921600);
#if MKS_V2
  pinMode(GATE_EN, OUTPUT);
  digitalWrite(GATE_EN, HIGH);  // ゲート駆動の 12 V を入れる (原点合わせより前に)
  delay(20);
#endif
  prefs.begin("twin", false);
  side = prefs.getChar("side", '?');
  boot_id = esp_random() | 1;
#if ENC_SHARED_BUS
  // 共有の線: 先に両方の CS を High にしてから SPI を始める (片方の CS が浮いていると MISO がぶつかる)
  pinMode(M0_ENC_BUS_CS, OUTPUT);
  digitalWrite(M0_ENC_BUS_CS, HIGH);
  pinMode(M1_ENC_BUS_CS, OUTPUT);
  digitalWrite(M1_ENC_BUS_CS, HIGH);
  enc_spi.begin(ENC_BUS_CLK, ENC_BUS_MISO, ENC_BUS_MOSI, -1);
#endif
  init_motor(0, M0_VOLTAGE_LIMIT, M0_PHASE_R, M0_ALIGN_V);
  init_motor(1, M1_VOLTAGE_LIMIT, M1_PHASE_R, M1_ALIGN_V);
  t_prev_us = t_pd_us = t_stream_us = micros();
  send_info();
}

// ---------------------------------------------------------------- ループ
static void control_1khz(float dt) {
  // 角度と角速度 (関節側)
  for (int i = 0; i < 2; i++) {
    float th = sensor[i].getAngle();
    if (!isfinite(th) || sensor[i].bad_streak >= ENC_BAD_STREAK) {
      flags |= F_SENSOR_ERR;
      continue;
    }
    if (!configured) {
      theta_prev[i] = th;
      continue;
    }
    const MotorConfig &m = cfg.m[i];
    // 2000 rad/s (約 19000 rpm) より速く動いたことになる値はセンサの読み違い
    if (fabsf(th - theta_prev[i]) > 2000.0f * dt) flags |= F_SENSOR_ERR;
    float raw_dq = m.sign * (th - theta_prev[i]) / (m.sensor_gear * dt);
    theta_prev[i] = th;
    q[i] = q0[i] + m.sign * (th - theta0[i]) / m.sensor_gear;
    float a = dt / (m.vel_tf + dt);
    dq[i] += a * (raw_dq - dq[i]);
  }

  // ウォッチドッグ
  if (enabled_mask && millis() - t_cmd_ms > cfg.watchdog_ms) {
    set_enabled(0);
    flags |= F_WATCHDOG;
  }
  if (flags & F_SENSOR_ERR) set_enabled(0);

  // トルク → 電流
  for (int i = 0; i < 2; i++) {
    float tau = 0;
    if (configured && ((enabled_mask >> i) & 1)) {
      const MotorConfig &m = cfg.m[i];
      const MotorCommand &c = cmd.m[i];
      if (m.mode == MODE_PD)
        tau = c.kp * (c.target - q[i]) - c.kd * dq[i] + c.tau_ff;
      else if (m.mode == MODE_TORQUE)
        tau = c.target + c.tau_ff;
      tau = constrain(tau, -m.tau_max, m.tau_max);
      float i_lim = m.i_max * m.kt * m.gear;
      tau = constrain(tau, -i_lim, i_lim);
      // 関節のトルク → センサの向きのトルク (sign/gear) → SimpleFOC の向き (sensor_direction) の電流
      float cur = (float)motor[i].sensor_direction * m.sign * tau / (m.gear * m.kt);
      motor[i].target = cur;
    } else {
      motor[i].target = 0;
    }
    tau_out[i] = tau;
  }
}

static void stream_state() {
  StatePayload s;
  s.seq_echo = cmd.seq;
  s.boot_id = boot_id;
  s.t_us = micros();
  s.flags = flags;
#if MKS_V2
  // IO13 (ADC2) を Arduino の analogRead で読むと, SimpleFOC が電流を読む ADC の設定とぶつかり,
  // モータを ON にした途端にファームが止まった (FW v6)。電圧は測らず設定値を返す
  s.vbus = SUPPLY_V;
#else
  s.vbus = SUPPLY_V;  // V1.0 は MKS に電圧を測る回路が無いので設定値
#endif
  for (int i = 0; i < 2; i++) {
    s.m[i].q = q[i];
    s.m[i].dq = dq[i];
    s.m[i].raw = sensor[i].getMechanicalAngle();
    s.m[i].iq = motor[i].current.q;
    s.m[i].tau = tau_out[i];
  }
  send_frame(T_STATE, &s, sizeof(s));
}

void loop() {
  for (int i = 0; i < 2; i++) {
    motor[i].loopFOC();
    motor[i].move();
  }
  poll_serial();
  uint32_t now = micros();
  if (now - t_pd_us >= PD_PERIOD_US) {
    float dt = (now - t_pd_us) * 1e-6f;
    t_pd_us = now;
    control_1khz(dt);
  }
  uint16_t hz = configured && cfg.stream_hz ? cfg.stream_hz : 50;
  if (now - t_stream_us >= 1000000UL / hz) {
    t_stream_us = now;
    stream_state();
  }
}
