class CANInterface:
    """
    CAN Bus interface for internal vehicle and robotics communication.
    Supports frame listening with optional message ID filtering and frame transmission.
    """

    def __init__(self, channel: str = "can0", bustype: str = "socketcan"):
        self.channel = channel
        self.bustype = bustype
        self._id_filter: set | None = None

    def set_filter(self, message_ids: list):
        """Restrict listen_stream to only invoke the callback for the given CAN IDs."""
        self._id_filter = set(message_ids)
        print(f"[{self.__class__.__name__}] Filter set to IDs: {[hex(i) for i in message_ids]}")

    def listen_stream(self, callback, max_frames: int = 1):
        """
        Listen for CAN frames and invoke callback for each received frame.
        In hardware deployments this runs continuously; here it delivers
        `max_frames` simulated frames for testability.
        """
        print(f"[{self.__class__.__name__}] Listening on {self.channel} ({self.bustype})...")
        for frame_idx in range(max_frames):
            msg_id = 0x100 + (frame_idx * 0x23) & 0x7FF
            if self._id_filter is not None and msg_id not in self._id_filter:
                continue
            payload = {
                "id": msg_id,
                "data": [(frame_idx + i) & 0xFF for i in range(8)],
                "dlc": 8,
                "channel": self.channel,
            }
            callback(payload)

    def send_frame(self, message_id: int, data: list) -> bool:
        """Transmit a CAN frame with the given arbitration ID and data bytes."""
        if not (0 <= message_id <= 0x7FF):
            raise ValueError(f"CAN message_id {hex(message_id)} out of 11-bit range")
        if len(data) > 8:
            raise ValueError("CAN data payload must be at most 8 bytes")
        print(
            f"[{self.__class__.__name__}] Sending frame id={hex(message_id)} "
            f"data={[hex(b) for b in data]} on {self.channel}"
        )
        return True
