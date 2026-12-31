#!/home/pi/LED_tests/treeLED/bin/python3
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
    # init strip
    strip = PixelStrip(**STRIP_CONFIG)
    strip.begin()

    # Create a socket object
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    # Bind the socket to the host and port
    host = '127.0.0.1'  # Localhost
    port = 65432        # Port to listen on
    server_socket.bind((host, port))

    # Start listening for incoming connections
    server_socket.listen(5)
    print("Server is listening...")

    conn, addr = server_socket.accept()
    while True:
        print(f"Connection from {addr}")

        try:
            # Receive the length of the serialized data (4 bytes)
            data_length_bytes = receive_all(conn, 4)
            data_length = int.from_bytes(data_length_bytes, 'big')

            # Receive the actual serialized data
            serialized_data = receive_all(conn, data_length)

            # Deserialize the data
            color_ints = pickle.loads(serialized_data)
            
            # Call the show function with the received list
            show(strip, color_ints)
        except Exception as e:
            print(f"An error occurred: {e}")
        finally:
            conn.close()


if __name__ == "__main__":
    server()
    pass
