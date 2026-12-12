"""Locally written stand-in for g2-firmware-emulator's g2emu.cfw_symbols.

The upstream emulator (PaulMcMillan/g2-firmware-emulator @ f30527c) is not
publicly available, so this reimplements only what
patches/host/keyboard_emulator_test.py uses: the layout of the appended CFW blob
inside the patched G2 2.3.0.24 image, and Thumb-2 BL / B.W decoding.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

LOAD_ADDRESS = 0x438000          # main-app execution address (build log: "load addr 0x00438000")
STOCK_ABI = Path(__file__).resolve().parents[3] / "stock_abi_230.json"


@dataclass
class CfwLayout:
    output_sha256: str
    appended_bytes: bytes
    appended_sha256: str
    executable_container_offset: int   # file offset of LOAD_ADDRESS
    injection_container_offset: int    # file offset of the appended blob
    injection_address: int             # execution address of the appended blob


def load_cfw_layout(patch_json):
    spec = json.loads(Path(patch_json).read_text())
    appends = [op for op in spec["patches"]
               if op.get("desc", "").startswith("append injected blobs to main-app payload")]
    assert len(appends) == 1, "expected exactly one appended main-app blob"
    op = appends[0]
    appended = bytes.fromhex(op["new"])
    assert op["old"] == "", "the blob must be a pure append"
    file_delta = int(json.loads(STOCK_ABI.read_text())["file_delta"], 16)
    exec_off = LOAD_ADDRESS - file_delta
    inj_off = op["offset"]
    return CfwLayout(
        output_sha256=spec["output_sha256"],
        appended_bytes=appended,
        appended_sha256=hashlib.sha256(appended).hexdigest(),
        executable_container_offset=exec_off,
        injection_container_offset=inj_off,
        injection_address=LOAD_ADDRESS + (inj_off - exec_off),
    )


@dataclass
class ThumbBranch:
    kind: str      # "bl" or "b.w"
    target: int    # execution address with the Thumb bit clear


def decode_thumb_branch(site, raw):
    """Decode a 32-bit Thumb-2 BL or B.W (encoding T4) at execution address site."""
    h1 = int.from_bytes(raw[0:2], "little")
    h2 = int.from_bytes(raw[2:4], "little")
    if (h1 & 0xF800) != 0xF000:
        raise ValueError(f"not a 32-bit branch at {site:#x}")
    if (h2 & 0xD000) == 0xD000:
        kind = "bl"
    elif (h2 & 0xD000) == 0x9000:
        kind = "b.w"
    else:
        raise ValueError(f"not BL/B.W at {site:#x}")
    s = (h1 >> 10) & 1
    j1, j2 = (h2 >> 13) & 1, (h2 >> 11) & 1
    i1, i2 = 1 - (j1 ^ s), 1 - (j2 ^ s)
    imm = (s << 24) | (i1 << 23) | (i2 << 22) | ((h1 & 0x3FF) << 12) | ((h2 & 0x7FF) << 1)
    if s:
        imm -= 1 << 25
    return ThumbBranch(kind=kind, target=(site + 4 + imm) & 0xFFFFFFFF)
