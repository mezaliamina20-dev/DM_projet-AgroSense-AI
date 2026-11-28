"""
Precision Agriculture Multi-Agent System (DM_projet)
Inter-Agent Communication & Messaging Protocol.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional


class MessageEnvelope:
    """Standardized JSON envelope for messages exchanged between agents."""
    def __init__(
        self,
        sender: str,
        recipient: str,
        message_type: str,
        payload: Dict[str, Any],
        correlation_id: Optional[str] = None
    ):
        self.sender = sender
        self.recipient = recipient
        self.message_type = message_type
        self.payload = payload
        self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.correlation_id = correlation_id or f"msg_{int(datetime.now().timestamp())}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "correlation_id": self.correlation_id,
            "timestamp": self.timestamp,
            "sender": self.sender,
            "recipient": self.recipient,
            "message_type": self.message_type,
            "payload": self.payload
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MessageEnvelope":
        envelope = cls(
            sender=data.get("sender", "unknown"),
            recipient=data.get("recipient", "broadcast"),
            message_type=data.get("message_type", "general"),
            payload=data.get("payload", {}),
            correlation_id=data.get("correlation_id")
        )
        envelope.timestamp = data.get("timestamp", envelope.timestamp)
        return envelope


def log_agent_interaction(envelope: MessageEnvelope, log_dir: Path):
    """Logs inter-agent communications for auditing and debugging."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "agent_communications.jsonl"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(envelope.to_dict()) + "\n")

