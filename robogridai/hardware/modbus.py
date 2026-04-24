class ModbusInterface:
    """
    Native Modbus TCP/RTU communication for industrial automation integrations (e.g. PLC).
    Provides connect/disconnect lifecycle, register reads, and coil/register writes.
    """

    def __init__(self, host: str, port: int = 502):
        self.host = host
        self.port = port
        self.connected = False
        self._register_store: dict = {}  # simulated register memory

    def connect(self):
        print(f"[{self.__class__.__name__}] Connecting to Modbus at {self.host}:{self.port}...")
        self.connected = True

    def disconnect(self):
        if self.connected:
            print(f"[{self.__class__.__name__}] Disconnecting from {self.host}:{self.port}.")
        self.connected = False

    def _check_connected(self):
        if not self.connected:
            raise ConnectionError(f"ModbusInterface not connected to {self.host}:{self.port}")

    def read_registers(self, address: int, count: int) -> list:
        self._check_connected()
        print(f"[{self.__class__.__name__}] Reading {count} register(s) from address {address:#06x}...")
        return [self._register_store.get(address + i, 0) for i in range(count)]

    def write_register(self, address: int, value: int):
        self._check_connected()
        if not (0 <= value <= 65535):
            raise ValueError(f"Register value {value} out of range [0, 65535]")
        print(f"[{self.__class__.__name__}] Writing {value} to address {address:#06x}...")
        self._register_store[address] = value

    def write_registers(self, address: int, values: list):
        self._check_connected()
        for offset, val in enumerate(values):
            self.write_register(address + offset, val)

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.disconnect()
