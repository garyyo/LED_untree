#!/usr/bin/env python3
import signal
import sys
import socket
import pickle
import rpi_ws281x
from rpi_ws281x import PixelStrip
from rpi_ws281x import Color


# LED strip configuration:
STRIP_CONFIG = {
    "num": 400,  # Number of LED pixels.
    "pin": 18,  # GPIO pin connected to the pixels (18 uses PWM!).
    # "pin": 10, # GPIO pin connected to the pixels (10 uses SPI /dev/spidev0.0).
    "freq_hz": 800000,  # LED signal frequency in hertz (usually 800khz)
    "dma": 10,  # DMA channel to use for generating signal (try 10)
    "invert": False,  # Set to 0 for darkest and 255 for brightest
    "brightness": 255,  # True to invert the signal (when using NPN transistor level shift)
    "channel": 0,  # set to '1' for GPIOs 13, 19, 41, 45 or 53
    "strip_type": rpi_ws281x.ws.WS2811_STRIP_RGB,  # the color config of the strip, normal is
}


def show(strip, color_ints):
    for i, color in enumerate(color_ints):
        strip[i] = color
        pass
    strip.show()


def receive_all(conn, length):
    """Helper function to ensure all data of the given length is received."""
    data = b''
    while len(data) < length:
        packet = conn.recv(length - len(data))
        if not packet:
            raise ConnectionError("Connection lost during data reception")
        data += packet
    return data


def server():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    strip = PixelStrip(**STRIP_CONFIG)
    strip.begin()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind(('127.0.0.1', 65432))
            server_socket.listen(1)
            print('Socket receiver on localhost:65432 (trusted local clients only)', flush=True)
            while True:
                conn, addr = server_socket.accept()
                with conn:
                    try:
                        while True:
                            size = int.from_bytes(receive_all(conn, 4), 'big')
                            if not 0 < size <= 1024 * 1024:
                                raise ValueError('Invalid frame size')
                            colors = pickle.loads(receive_all(conn, size))
                            if len(colors) != STRIP_CONFIG['num']:
                                raise ValueError('Frame has wrong LED count')
                            show(strip, colors)
                    except (ConnectionError, ValueError, EOFError, pickle.UnpicklingError) as exc:
                        print(f'Client disconnected: {exc}', flush=True)
    finally:
        show(strip, [0] * STRIP_CONFIG['num'])


if __name__ == '__main__':
    server()
