"""Encrypted enrollment records. No key is generated or persisted on startup."""

import os
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PREFIX = b"SG01"
VECTOR_SIZE = 512 * 4


class Vault:
    def __init__(self, key):
        if len(key) != 32:
            raise ValueError("Expected a 32-byte enrollment key")
        self.cipher = AESGCM(key)

    @classmethod
    def configured(cls):
        try:
            return cls(bytes.fromhex(os.environ["SG_ENROLLMENT_KEY"]))
        except (KeyError, ValueError):
            raise ValueError(
                "Set SG_ENROLLMENT_KEY to the saved 64-character hex key."
            ) from None

    def seal(self, sid, name, embedding):
        if (
            not sid.strip()
            or len(sid) > 40
            or not name.strip()
            or len(name) > 120
            or len(embedding) != VECTOR_SIZE
        ):
            raise ValueError("Invalid student ID, name or face vector.")
        nonce = os.urandom(12)
        return (
            PREFIX
            + nonce
            + self.cipher.encrypt(
                nonce, bytes(embedding) + name.encode(), PREFIX + sid.encode()
            )
        )

    def read(self, sid, record):
        record = bytes(record)
        if not record.startswith(PREFIX) or len(record) <= VECTOR_SIZE + 32:
            raise ValueError(
                "Unprotected or invalid enrollment. Check the migration instructions."
            )
        try:
            data = self.cipher.decrypt(record[4:16], record[16:], PREFIX + sid.encode())
            return data[VECTOR_SIZE:].decode(), data[:VECTOR_SIZE]
        except (InvalidTag, UnicodeError):
            raise ValueError(
                "Enrollment verification failed. Check the database and key."
            ) from None
