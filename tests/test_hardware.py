"""
Unit Tests for RoboGridAI Hardware Protocols
"""
import pytest
from robogridai.hardware.modbus import ModbusInterface
from robogridai.hardware.can_bus import CANInterface
from robogridai.hardware.uart import UARTInterface


def test_modbus_raises_before_connect():
    modbus = ModbusInterface(host="127.0.0.1", port=502)
    with pytest.raises(ConnectionError):
        modbus.read_registers(0, 1)


def test_modbus_connect_and_read():
    modbus = ModbusInterface(host="127.0.0.1", port=502)
    modbus.connect()
    assert modbus.connected is True
    registers = modbus.read_registers(0, 5)
    assert len(registers) == 5


def test_modbus_write_and_read_back():
    modbus = ModbusInterface(host="127.0.0.1")
    modbus.connect()
    modbus.write_register(0x10, 42)
    values = modbus.read_registers(0x10, 1)
    assert values[0] == 42


def test_modbus_disconnect():
    modbus = ModbusInterface(host="127.0.0.1")
    modbus.connect()
    modbus.disconnect()
    assert modbus.connected is False
    with pytest.raises(ConnectionError):
        modbus.read_registers(0, 1)


def test_modbus_context_manager():
    with ModbusInterface(host="127.0.0.1") as mb:
        assert mb.connected is True
        mb.write_register(0x01, 100)
    assert mb.connected is False


def test_can_interface_callback():
    can = CANInterface()
    received = []
    can.listen_stream(lambda msg: received.append(msg))
    assert len(received) == 1
    assert "id" in received[0]
    assert "data" in received[0]
    assert "dlc" in received[0]


def test_can_send_frame():
    can = CANInterface()
    result = can.send_frame(message_id=0x123, data=[0x01, 0x02])
    assert result is True


def test_can_id_filter():
    can = CANInterface()
    can.set_filter([0x123])
    received = []
    can.listen_stream(lambda msg: received.append(msg), max_frames=5)
    # Only frames matching the filter should be delivered
    for msg in received:
        assert msg["id"] in {0x123}


def test_uart_send_command():
    uart = UARTInterface()
    assert uart.send_command(b"test") is True


def test_uart_receive_response():
    uart = UARTInterface()
    uart.send_command(b"\x10\x20")
    response = uart.receive_response()
    assert isinstance(response, bytes)
    assert len(response) == 2  # ACK echoed back


def test_uart_flush():
    uart = UARTInterface()
    uart.send_command(b"\xFF\x00")
    uart.flush()
    assert uart.receive_response() == b""
