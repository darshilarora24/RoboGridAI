class UARTInterface:
    """
    Serial UART interface for embedded systems and sensors.
    Supports command transmission and response reception with configurable framing.
    """

    def __init__(self, port: str = "/dev/ttyAMA0", baudrate: int = 115200):
        self.port = port
        self.baudrate = baudrate
        self._rx_buffer: bytes = b""

    def send_command(self, payload: bytes) -> bool:
        """Transmit `payload` over the serial port and return True on success."""
        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
        print(
            f"[{self.__class__.__name__}] Sending {len(payload)} byte(s) "
            f"on {self.port} at {self.baudrate} baud: {payload.hex()}"
        )
        # Simulate a minimal ACK echoed back from the device
        self._rx_buffer = bytes([b ^ 0xFF for b in payload])
        return True

    def receive_response(self, num_bytes: int = 0) -> bytes:
        """
        Return bytes from the receive buffer.
        If num_bytes == 0, drain the entire buffer; otherwise return up to num_bytes.
        """
        if num_bytes == 0 or num_bytes >= len(self._rx_buffer):
            data, self._rx_buffer = self._rx_buffer, b""
        else:
            data, self._rx_buffer = self._rx_buffer[:num_bytes], self._rx_buffer[num_bytes:]
        print(
            f"[{self.__class__.__name__}] Received {len(data)} byte(s) from {self.port}: {data.hex()}"
        )
        return data

    def flush(self):
        """Discard any unread bytes in the receive buffer."""
        discarded = len(self._rx_buffer)
        self._rx_buffer = b""
        print(f"[{self.__class__.__name__}] Flushed {discarded} byte(s) from RX buffer.")
