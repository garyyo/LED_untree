"""One-LED calibration worker, controlled over SSH standard input/output."""
import argparse
import json
import signal
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=400)
    parser.add_argument('--pin', type=int, default=18)
    parser.add_argument('--brightness', type=int, default=64)
    args = parser.parse_args()
    if args.count < 1 or not 1 <= args.brightness <= 255:
        parser.error('count must be positive and brightness must be 1..255')
    # Lazy import: --help and protocol tests never initialize hardware.
    import rpi_ws281x
    from rpi_ws281x import PixelStrip, Color
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    strip = PixelStrip(num=args.count, pin=args.pin, freq_hz=800000, dma=10,
                       invert=False, brightness=args.brightness, channel=0,
                       strip_type=rpi_ws281x.ws.WS2811_STRIP_RGB)
    strip.begin()

    def set_light(index):
        for i in range(args.count):
            strip.setPixelColor(i, Color(255, 255, 255) if i == index else 0)
        strip.show()

    try:
        set_light(-1)
        print(json.dumps({'ready': True, 'count': args.count}), flush=True)
        for line in sys.stdin:
            try:
                index = int(line.strip())
                if not -1 <= index < args.count:
                    raise ValueError('LED index out of range')
                set_light(index)
                print(json.dumps({'ok': index}), flush=True)
            except ValueError as exc:
                print(json.dumps({'error': str(exc)}), flush=True)
    finally:
        set_light(-1)


if __name__ == '__main__':
    main()
