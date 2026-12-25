#!/usr/bin/env python3
"""
เก็บ raw EEG จาก TGAM: กด Enter เริ่ม, กด Enter หยุด, แล้วเลือกว่าจะเซฟเป็นอะไร

ติดตั้ง:            sudo apt install python3-serial
เก็บไว้ train:      python3 collect.py          -> data/pos_1.csv, data/neg_1.csv ...
เก็บไว้ test:       python3 collect.py test     -> test/pos_1.csv, test/neg_1.csv ...
ระบุพอร์ตเอง:       python3 collect.py /dev/rfcomm0
"""
import csv
import glob
import os
import re
import sys
import threading
import time

import serial

BAUD = 57600
FS = 512          # TGAM ส่ง raw 512 ค่า/วินาที
CUT_END = 1.0     # ตัดวินาทีสุดท้ายทิ้ง เพราะขยับมือไปกดหยุด


class Parser:
    """แกะแพ็กเก็ต TGAM: AA AA | ความยาว | ข้อมูล | checksum"""

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data):
        self.buf += data
        out = []
        while True:
            i = self.buf.find(b"\xaa\xaa")
            if i < 0:
                del self.buf[:-1]
                return out
            del self.buf[:i]
            if len(self.buf) < 3:
                return out
            n = self.buf[2]
            if n >= 0xAA:
                del self.buf[:1]
                continue
            if len(self.buf) < n + 4:
                return out
            body = bytes(self.buf[3:3 + n])
            if (~sum(body)) & 0xFF != self.buf[3 + n]:
                del self.buf[:1]          # ข้อมูลเพี้ยน ข้ามไปหาแพ็กเก็ตถัดไป
                continue
            del self.buf[:n + 4]
            i = 0
            while i < n:
                code = body[i]
                if code < 0x80:           # ค่า 1 ไบต์
                    if code == 0x02 and i + 1 < n:
                        out.append(("poor", body[i + 1]))
                    i += 2
                else:                     # ค่าหลายไบต์
                    size = body[i + 1] if i + 1 < n else 0
                    if code == 0x80 and size == 2 and i + 3 < n:
                        out.append(("raw", int.from_bytes(body[i + 2:i + 4], "big", signed=True)))
                    i += 2 + size


def read(ser, parser):
    return parser.feed(ser.read(ser.in_waiting or 1))


def check(ser, sec=2.0):
    """ฟังสั้นๆ -> (จำนวน raw, ค่า poor_signal ล่าสุด)"""
    ser.reset_input_buffer()
    parser, raw, poor = Parser(), 0, None
    end = time.time() + sec
    while time.time() < end:
        for k, v in read(ser, parser):
            if k == "raw":
                raw += 1
            else:
                poor = v
    return raw, poor


def connect(port):
    ports = [port] if port else sorted(
        glob.glob("/dev/rfcomm*") + glob.glob("/dev/ttyUSB*") +
        glob.glob("/dev/ttyACM*") + glob.glob("/dev/serial0"))
    if not ports:
        sys.exit("ไม่เจอพอร์ตเลย ต้องต่อ Bluetooth (rfcomm) หรือเสียบ USB ก่อน")
    for p in ports:
        print(f"ลอง {p} ...", end=" ", flush=True)
        try:
            ser = serial.Serial(p, BAUD, timeout=0.05)
        except (serial.SerialException, OSError) as e:
            print("เปิดไม่ได้:", e)
            continue
        raw, _ = check(ser, 3)
        if raw > 50:
            print("เจอ TGAM แล้ว")
            return ser
        print("ไม่มีค่า raw")
        ser.close()
    sys.exit("อ่าน TGAM ไม่ได้ เช็กว่าเปิดเซนเซอร์แล้ว และไม่มีโปรแกรมอื่นต่ออยู่")


def record(ser):
    """อัดไปเรื่อยๆ จนกว่าจะกด Enter"""
    parser, rows, poor, shown = Parser(), [], "", -1
    stop = threading.Thread(target=sys.stdin.readline, daemon=True)
    ser.reset_input_buffer()
    start = time.time()
    stop.start()
    while stop.is_alive():
        for k, v in read(ser, parser):
            if k == "poor":
                poor = v
            else:
                rows.append((round(time.time() - start, 4), v, poor))
        now = int(time.time() - start)
        if now != shown:
            shown = now
            print(f"\r  ● กำลังบันทึก {now:3d} วินาที | {len(rows)} ค่า | "
                  f"poor_signal {poor} | กด Enter เพื่อหยุด   ", end="", flush=True)
    total = time.time() - start
    return [r for r in rows if r[0] <= total - CUT_END], total


def next_path(folder, label):
    os.makedirs(folder, exist_ok=True)
    used = [int(m.group(1)) for f in os.listdir(folder)
            for m in [re.fullmatch(rf"{label}_(\d+)\.csv", f)] if m]
    return os.path.join(folder, f"{label}_{max(used, default=0) + 1}.csv")


def main():
    args = sys.argv[1:]
    folder = "test" if "test" in args else "data"
    port = "com5"
    ser = connect(port)

    while True:
        have = {x: len(glob.glob(f"{folder}/{x}_*.csv")) for x in ("pos", "neg")}
        _, poor = check(ser)
        print("\n" + "-" * 46)
        print(f"โฟลเดอร์ {folder}/  positive {have['pos']} ไฟล์ | negative {have['neg']} ไฟล์")
        if poor is not None:
            print(f"สัญญาณ: {poor} " + ("(ดี)" if poor == 0 else "(ยังไม่ดี ขยับเซนเซอร์ให้แนบผิว ควรเป็น 0)"))
        if input("กด Enter เพื่อเริ่มบันทึก (q = ออก): ").strip().lower() == "q":
            break

        rows, total = record(ser)
        if not rows:
            print("  ไม่ได้ข้อมูลเลย เซนเซอร์อาจหลุด")
            continue
        kept = total - CUT_END
        rate = len(rows) / kept
        bad = sum(r[2] not in ("", 0) for r in rows) / len(rows)
        print(f"\n  หยุดแล้ว ได้ {kept:.0f} วินาที | {rate:.0f} ค่า/วินาที | สัญญาณไม่ดี {bad:.0%}")
        if kept < 20:
            print("  ** สั้นไป แนะนำ 60 วินาที **")
        if abs(rate - FS) > 0.05 * FS:
            print(f"  ** ควรได้ราว {FS} ค่า/วินาที ข้อมูลอาจหลุดระหว่างทาง แนะนำให้เก็บใหม่ **")
        if bad > 0.3:
            print("  ** สัญญาณไม่ดีเยอะ แนะนำให้เก็บใหม่ **")

        choice = ""
        while choice not in ("1", "2", "0"):
            choice = input("  1 = positive, 2 = negative, 0 = ไม่บันทึก: ").strip()
        if choice == "0":
            print("  ไม่บันทึก")
            continue
        path = next_path(folder, "pos" if choice == "1" else "neg")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "raw", "poor_signal"])
            w.writerows(rows)
        print(f"  บันทึก {path} แล้ว")
    ser.close()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nออกแล้ว ไฟล์ที่เซฟไว้ยังอยู่")
    except (serial.SerialException, OSError) as e:
        sys.exit(f"\nเซนเซอร์หลุด ({e}) ต่อใหม่แล้วรันอีกครั้ง ไฟล์ที่เซฟไว้ยังอยู่")