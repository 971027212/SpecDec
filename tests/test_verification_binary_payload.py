from __future__ import annotations

import unittest
from array import array

from specplatform.verification import (
    array_from_blob,
    array_values_to_blob,
    pack_binary_envelope,
    unpack_binary_envelope,
)


class BinaryPayloadEnvelopeTest(unittest.TestCase):
    def test_binary_envelope_round_trips_json_metadata_and_typed_blobs(self) -> None:
        blobs = [
            array_values_to_blob(array("i", [1, 2, 3]), typecode="i", converter=int),
            array_values_to_blob([0.25, 0.75], typecode="f", converter=float),
        ]

        body = pack_binary_envelope(
            {"request_id": "req-1", "blob_refs": [0, 1]},
            blobs,
        )
        payload, decoded_blobs = unpack_binary_envelope(body)

        self.assertEqual(payload, {"request_id": "req-1", "blob_refs": [0, 1]})
        self.assertEqual([list(array_from_blob(blob, typecode="i")) for blob in decoded_blobs[:1]], [[1, 2, 3]])
        values = list(array_from_blob(decoded_blobs[1], typecode="f"))
        self.assertEqual([round(float(value), 6) for value in values], [0.25, 0.75])

    def test_binary_envelope_rejects_wrong_magic(self) -> None:
        body = pack_binary_envelope({"ok": True}, [], magic=b"SPEC0001")

        with self.assertRaisesRegex(ValueError, "invalid magic"):
            unpack_binary_envelope(body)


if __name__ == "__main__":
    unittest.main()
