// TWIN の目 (XIAO ESP32C3, I2C スレーブ 0x49)
// LED: OST4ML8132A x3 (シリアル制御, WS2812 と同じ信号と見ている) を D10 (GPIO10) から。LED1 が上
// I2C: SDA D4 (GPIO6), SCL D5 (GPIO7), Pi 4 の I2C1。プルアップは Pi 側 (1.8 kΩ)
// FP_INT: D3 (GPIO5)。今は使わない (離しておく)
//
// Pi からは書き込みだけ (コマンド番号 + データ)。点滅やフェードは XIAO の中で回すので, Pi は出来事を 1 回送るだけでよい
//   0x01 BASE   mode r g b period          ふだんの表示 (period は 10 ms 単位)
//   0x02 EVENT  mode r g b period count    一時の表示を count 回 (1 回 = period) 出してから BASE に戻る。count 0 は BASE を上書きしない限り続ける
//   0x03 LEDS   r1 g1 b1 r2 g2 b2 r3 g3 b3  3 つを別の色で点けっぱなし (BASE を置き換える)
//   0x04 BRIGHT v                          全体の明るさ 0..255
//   0x05 PING                              生きている知らせ (データ無し)。どのコマンドも PING を兼ねる
//   mode: 0 消す, 1 点けっぱなし, 2 点滅, 3 ふわっと (呼吸), 4 上から下へ流れる
// 読み出し (任意): 1 バイト。下位 4 ビットが版, 上位 4 ビットが受け取ったコマンドの数の下位 4 ビット
//   Pi 4 はクロックストレッチに弱いので, 読み出す値は先に送信バッファに入れておく (Wire.slaveWrite)
// Pi から TIMEOUT_MS 何も来なければ「Pi と話せない」表示 (赤のふわっと, 暗め) にする
//
// 使うライブラリ: Adafruit NeoPixel (ボードは esp32 by Espressif 3.x, XIAO_ESP32C3)

#include <Wire.h>
#include <Adafruit_NeoPixel.h>

#define I2C_ADDR   0x49
#define PIN_SDA    6
#define PIN_SCL    7
#define PIN_LED    10
#define PIN_INT    5
#define NUM_LED    3
#define FW_VER     1
#define TIMEOUT_MS 2000
#define FRAME_MS   10

// 色の並びが違えば NEO_BGR を NEO_RGB, NEO_GRB などに替える
Adafruit_NeoPixel strip(NUM_LED, PIN_LED, NEO_BGR + NEO_KHZ800);

struct Anim {
  uint8_t mode = 0, r = 0, g = 0, b = 0;
  uint16_t period = 100;       // 10 ms 単位
  uint8_t count = 0;           // EVENT だけ。0 は続ける
  bool per_led = false;
  uint8_t rgb[NUM_LED][3] = {};
  uint32_t t0 = 0;
};

volatile bool rx_new = false;
volatile uint8_t rx_buf[16];
volatile uint8_t rx_len = 0;
volatile uint8_t rx_count = 0;
volatile uint32_t last_rx_ms = 0;

Anim base_anim, event_anim, lost_anim;
bool event_on = false;
uint8_t bright = 80;

void onReceive(int n) {
  uint8_t i = 0;
  while (Wire.available() && i < sizeof(rx_buf)) rx_buf[i++] = Wire.read();
  while (Wire.available()) Wire.read();
  rx_len = i;
  rx_new = true;
  rx_count++;
  last_rx_ms = millis();
}

void preloadStatus() {
  uint8_t st = (uint8_t)((rx_count & 0x0F) << 4) | (FW_VER & 0x0F);
  Wire.slaveWrite(&st, 1);
}

// 1 色の明るさの係数 (0..255) を時刻から
uint8_t level(const Anim &a, uint32_t now, int led) {
  uint32_t per = (uint32_t)max<uint16_t>(a.period, 1) * 10;
  uint32_t ph = (now - a.t0) % per;
  switch (a.mode) {
    case 0: return 0;
    case 1: return 255;
    case 2: return ph < per / 2 ? 255 : 0;
    case 3: {                                      // 三角波を 2 乗して呼吸に
      uint32_t x = ph < per / 2 ? ph : per - ph;   // 0 .. per/2
      uint32_t v = x * 510 / per;                  // 0 .. 255
      return (uint8_t)(v * v / 255);
    }
    case 4: {                                      // 上 (LED1) から下へ
      uint32_t k = ph * NUM_LED / per;
      return (int)k == led ? 255 : 20;
    }
  }
  return 0;
}

void show(const Anim &a, uint32_t now) {
  for (int i = 0; i < NUM_LED; i++) {
    uint8_t lv = level(a, now, i);
    uint8_t r = a.per_led ? a.rgb[i][0] : a.r;
    uint8_t g = a.per_led ? a.rgb[i][1] : a.g;
    uint8_t b = a.per_led ? a.rgb[i][2] : a.b;
    strip.setPixelColor(i, strip.Color(r * lv / 255, g * lv / 255, b * lv / 255));
  }
  strip.setBrightness(bright);
  strip.show();
}

void handle(const uint8_t *d, uint8_t n) {
  if (n < 1) return;
  uint32_t now = millis();
  switch (d[0]) {
    case 0x01:
      if (n >= 6) {
        base_anim = Anim();
        base_anim.mode = d[1]; base_anim.r = d[2]; base_anim.g = d[3]; base_anim.b = d[4];
        base_anim.period = d[5]; base_anim.t0 = now;
      }
      break;
    case 0x02:
      if (n >= 7) {
        event_anim = Anim();
        event_anim.mode = d[1]; event_anim.r = d[2]; event_anim.g = d[3]; event_anim.b = d[4];
        event_anim.period = d[5]; event_anim.count = d[6]; event_anim.t0 = now;
        event_on = true;
      }
      break;
    case 0x03:
      if (n >= 10) {
        base_anim = Anim();
        base_anim.mode = 1; base_anim.per_led = true; base_anim.t0 = now;
        for (int i = 0; i < NUM_LED; i++)
          for (int c = 0; c < 3; c++) base_anim.rgb[i][c] = d[1 + 3 * i + c];
      }
      break;
    case 0x04:
      if (n >= 2) bright = d[1];
      break;
    case 0x05:
    default:
      break;                                       // PING (どのコマンドでも last_rx_ms は更新済み)
  }
}

void setup() {
  pinMode(PIN_INT, INPUT);                         // FP_INT は離しておく
  strip.begin();
  strip.clear();
  strip.show();

  // 起動中: 白の上から下へ (Pi が立ち上がるまで)
  base_anim.mode = 4; base_anim.r = 255; base_anim.g = 255; base_anim.b = 255; base_anim.period = 90;
  lost_anim.mode = 3; lost_anim.r = 255; lost_anim.g = 0; lost_anim.b = 0; lost_anim.period = 200;

  Wire.onReceive(onReceive);
  Wire.onRequest(preloadStatus);
  Wire.begin((uint8_t)I2C_ADDR, PIN_SDA, PIN_SCL, 100000);
  preloadStatus();
  last_rx_ms = 0;
}

void loop() {
  static uint32_t next = 0;
  uint32_t now = millis();

  if (rx_new) {
    uint8_t d[16], n;
    noInterrupts();
    n = rx_len;
    for (uint8_t i = 0; i < n; i++) d[i] = rx_buf[i];
    rx_new = false;
    interrupts();
    handle(d, n);
    preloadStatus();
  }

  if ((int32_t)(now - next) < 0) return;
  next = now + FRAME_MS;

  // 一度でも受け取った後に TIMEOUT_MS 途切れたら「Pi と話せない」
  bool lost = last_rx_ms != 0 && (now - last_rx_ms) > TIMEOUT_MS;
  if (lost) { show(lost_anim, now); return; }

  if (event_on) {
    uint32_t per = (uint32_t)max<uint16_t>(event_anim.period, 1) * 10;
    if (event_anim.count != 0 && now - event_anim.t0 >= per * event_anim.count) {
      event_on = false;
    } else {
      show(event_anim, now);
      return;
    }
  }
  show(base_anim, now);
}
