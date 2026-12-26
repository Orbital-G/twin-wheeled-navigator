// AS5048A (SPI 版) を MKS ESP32 FOC V1.0 のエンコーダ端子 (6 ピン: 5V, 3.3V, SDA, SCL, I, GND) で読む。
//
// 端子に信号線は 3 本しかないので:  SCL → CLK,  SDA → MISO,  I → CSn,  MOSI はセンサの側で 3.3V につなぐ。
// MOSI が常に High だと送るコマンドは毎回 0xFFFF (角度の読み出し 0x3FFF + 読みのビット + 偶数パリティ) になり,
// 角度を読むだけならこれで足りる。エラーフラグ (EF) は消せない (消すコマンド 0x4001 を送れない) ので見ない。
// 返事は 1 つ前のフレームのコマンドへの答えなので, 1 回の読みで 2 フレーム送って 2 つ目の答えを使う (古い値を使わない)。
// パリティが合わない, 線が浮いた形 (0x0000, 0xFFFF) の時は負の値を返し, SimpleFOC の Sensor::update はその回を捨てる。
#pragma once
#include <Arduino.h>
#include <SPI.h>
#include <SimpleFOC.h>

class AS5048A : public Sensor {
 public:
  // 1 個で 1 つの SPI を使う時。mosi はボードのどこにもつながっていないピンを渡す
  // (-1 だと Arduino-ESP32 2.0 が HSPI 13 / VSPI 23 を勝手に使う)
  AS5048A(uint8_t bus, int8_t sck, int8_t miso, int8_t mosi, int8_t cs, uint32_t hz)
      : own_(bus), shared_(nullptr), sck_(sck), miso_(miso), mosi_(mosi), cs_(cs), settings_(hz, MSBFIRST, SPI_MODE1) {}

  // 2 個で CLK と MISO を共有する時。shared は呼ぶ側で begin しておく (全部の CS を High にしてから)
  AS5048A(SPIClass *shared, int8_t cs, uint32_t hz)
      : own_(VSPI), shared_(shared), sck_(-1), miso_(-1), mosi_(-1), cs_(cs), settings_(hz, MSBFIRST, SPI_MODE1) {}

  void init() override {
    pinMode(cs_, OUTPUT);
    digitalWrite(cs_, HIGH);
    if (!shared_) own_.begin(sck_, miso_, mosi_, -1);
    for (int k = 0; k < 20 && read_word() < 0; k++) delay(1);   // 起動の直後
    Sensor::init();
  }

  float getSensorAngle() override {
    int32_t v = read_word();
    if (v < 0) v = read_word();   // 1 回だけ読み直す
    if (v < 0) {
      bad++;
      if (bad_streak < 0xFFFF) bad_streak++;
      return -1.0f;
    }
    // モータを回すと雑音で, パリティを通ってしまう読み違いがたまに出る。前の値から 30 deg 以上飛んだ値は
    // 3 回までは捨てる (1 回の読みの間にそれだけ回ることは無い)。4 回続いたら本当に動いたとみなす
    if (have_last_) {
      int32_t d = v - last_;
      if (d > 8192) d -= 16384;
      if (d < -8192) d += 16384;
      if ((d > 1365 || d < -1365) && jump_run_ < 3) {
        jump_run_++;
        bad++;
        if (bad_streak < 0xFFFF) bad_streak++;
        return -1.0f;
      }
    }
    jump_run_ = 0;
    last_ = v;
    have_last_ = true;
    bad_streak = 0;
    return (float)v * (_2PI / 16384.0f);
  }

  uint32_t bad = 0;          // 捨てた回数の合計
  uint16_t bad_streak = 0;   // 続けて捨てた回数 (main.cpp がこれでセンサの故障とみなす)

 private:
  uint16_t frame() {
    digitalWrite(cs_, LOW);
    uint16_t r = spi().transfer16(0xFFFF);
    digitalWrite(cs_, HIGH);
    return r;
  }

  int32_t read_word() {
    spi().beginTransaction(settings_);
    frame();                    // 角度の読み出しを頼む
    delayMicroseconds(1);       // CSn が High の時間 350 ns 以上
    uint16_t r = frame();       // その答え
    spi().endTransaction();
    if (r == 0x0000 || r == 0xFFFF) return -1;           // MISO が浮いている, センサが無い
    if (__builtin_popcount(r) & 1) return -1;             // 偶数パリティ (16 ビット全体)
    return r & 0x3FFF;
  }

  // 自分の中を指すポインタは持たない (配列の初期化でコピーされると古い方を指してしまう)
  SPIClass &spi() { return shared_ ? *shared_ : own_; }
  SPIClass own_;        // 1 個で使う時の SPI (共有の時は使わない)
  SPIClass *shared_;    // 共有の SPI (1 個で使う時は nullptr)
  int8_t sck_, miso_, mosi_, cs_;
  SPISettings settings_;
  int32_t last_ = 0;        // 最後に使った値 (0..16383)
  bool have_last_ = false;
  uint8_t jump_run_ = 0;    // 続けて捨てた「飛んだ値」の数
};
