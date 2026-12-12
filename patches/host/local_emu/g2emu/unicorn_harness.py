"""Locally written stand-in for g2-firmware-emulator's g2emu.unicorn_harness.

Runs code from the patched G2 image under Unicorn (Cortex-M, Thumb). Only the
appended CFW blob may execute freely. Any jump into stock firmware must hit an
explicitly hooked import; anything else stops with UnknownImport ("fail closed").

API reconstructed from its use in patches/host/keyboard_emulator_test.py.
"""
from dataclasses import dataclass, field
import struct

from unicorn import Uc, UcError, UC_ARCH_ARM, UC_MODE_THUMB, UC_MODE_MCLASS, UC_HOOK_CODE
from unicorn import UC_HOOK_MEM_UNMAPPED, UC_HOOK_MEM_FETCH_PROT
from unicorn.arm_const import (
    UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3, UC_ARM_REG_SP,
    UC_ARM_REG_LR, UC_ARM_REG_PC, UC_ARM_REG_XPSR, UC_CPU_ARM_CORTEX_M7,
)

from .cfw_symbols import LOAD_ADDRESS

RETURN_SENTINEL = 0x0F000000     # LR for top-level calls; reaching it ends the call
STACK_TOP = 0x30080000
STACK_SIZE = 0x80000
SCRATCH_BASE = 0x31000000        # buffers created by the test
HEAP_BASE = 0x20400000           # HarnessAllocator; must be SRAM (CFW_CONTEXT_POINTER_VALID: 0x20000000..0x207fffff)
REGION_SIZE = 0x400000
SRAM_BASE, SRAM_SIZE = 0x20000000, 0x00300000   # stock RAM incl. 0x2029f59c context slot
MAX_INSTRUCTIONS = 5_000_000
ARG_REGS = (UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3)


class UnknownImport(Exception):
    pass


@dataclass
class ImportCall:
    address: int
    args: tuple
    stack_pointer: int
    stack_words: tuple
    return_address: int


@dataclass
class ImportOutcome:
    """Returned by a hook to resume somewhere other than the caller's LR."""
    resume_address: int
    stack_pointer: int = None
    return_value: int = None


@dataclass
class CallResult:
    return_value: int


def _align(n, a):
    return (n + a - 1) & ~(a - 1)


class CfwUnicornHarness:
    def __init__(self, executable, layout):
        self.layout = layout
        self.uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
        try:
            self.uc.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M7)   # M-profile with FPv5 (covers fpv4-sp)
        except Exception:
            pass
        self.code_end = LOAD_ADDRESS + len(executable)
        self.uc.mem_map(LOAD_ADDRESS, _align(len(executable), 0x1000))
        self.uc.mem_write(LOAD_ADDRESS, bytes(executable))
        self.uc.mem_map(SRAM_BASE, SRAM_SIZE)
        self.uc.mem_map(STACK_TOP - STACK_SIZE, STACK_SIZE + 0x1000)   # headroom: stack_words reads above SP
        self.uc.mem_map(SCRATCH_BASE, REGION_SIZE)
        self.uc.mem_map(HEAP_BASE, REGION_SIZE)
        self.uc.mem_map(RETURN_SENTINEL, 0x1000)
        self.scratch_next = SCRATCH_BASE
        self.heap_next = HEAP_BASE
        self.imports = {}
        self.import_calls = []
        self.covered_addresses = set()
        self._error = None
        blob = layout.injection_address
        self.uc.hook_add(UC_HOOK_CODE, self._on_blob, begin=blob, end=self.code_end - 1)
        self.uc.hook_add(UC_HOOK_CODE, self._on_stock, begin=LOAD_ADDRESS, end=blob - 1)
        self.uc.hook_add(UC_HOOK_MEM_UNMAPPED, self._on_unmapped)

    # ---- memory helpers -------------------------------------------------
    def allocate_scratch(self, size):
        ptr = self.scratch_next
        self.scratch_next = _align(ptr + max(size, 1), 8)
        assert self.scratch_next < SCRATCH_BASE + REGION_SIZE, "scratch exhausted"
        return ptr

    def allocate_heap(self, size, fill=0xA5):
        ptr = _align(self.heap_next, 8)
        self.heap_next = ptr + max(size, 1) + 16       # 16-byte gap between blocks
        assert self.heap_next < HEAP_BASE + REGION_SIZE, "heap exhausted"
        self.uc.mem_write(ptr, bytes([fill]) * size)
        return ptr

    def read_u32(self, addr):
        return struct.unpack("<I", bytes(self.uc.mem_read(addr, 4)))[0]

    def write_u32(self, addr, value):
        self.uc.mem_write(addr, struct.pack("<I", value & 0xFFFFFFFF))

    # ---- imports ----------------------------------------------------------
    def hook_import(self, address, handler):
        self.imports[address & ~1] = handler

    def _on_blob(self, uc, address, size, data):
        self.covered_addresses.add(address)

    def _on_stock(self, uc, address, size, data):
        handler = self.imports.get(address)
        if handler is None:
            self._error = UnknownImport(f"unhooked stock code reached at {address:#x}")
            uc.emu_stop()
            return
        sp = uc.reg_read(UC_ARM_REG_SP)
        lr = uc.reg_read(UC_ARM_REG_LR)
        call = ImportCall(
            address=address,
            args=tuple(uc.reg_read(r) for r in ARG_REGS),
            stack_pointer=sp,
            stack_words=struct.unpack("<8I", bytes(uc.mem_read(sp, 32))),
            return_address=lr,
        )
        self.import_calls.append(call)
        try:
            result = handler(self, call)
        except BaseException as exc:          # surface assertion failures from hooks
            self._error = exc
            uc.emu_stop()
            return
        if isinstance(result, ImportOutcome):
            if result.return_value is not None:
                uc.reg_write(UC_ARM_REG_R0, result.return_value & 0xFFFFFFFF)
            if result.stack_pointer is not None:
                uc.reg_write(UC_ARM_REG_SP, result.stack_pointer)
            uc.reg_write(UC_ARM_REG_PC, result.resume_address | 1)
        else:
            if result is not None:
                uc.reg_write(UC_ARM_REG_R0, int(result) & 0xFFFFFFFF)
            uc.reg_write(UC_ARM_REG_PC, lr | 1)

    def _on_unmapped(self, uc, access, address, size, value, data):
        pc = uc.reg_read(UC_ARM_REG_PC)
        self._error = MemoryError(f"unmapped access at {address:#x} (pc {pc:#x}, access {access})")
        return False

    # ---- calls ------------------------------------------------------------
    def call_address(self, address, *args, initial_registers=None):
        uc = self.uc
        for reg, value in zip(ARG_REGS, args):
            uc.reg_write(reg, value & 0xFFFFFFFF)
        for reg, value in (initial_registers or {}).items():
            uc.reg_write(reg, value & 0xFFFFFFFF)
        uc.reg_write(UC_ARM_REG_SP, STACK_TOP)
        uc.reg_write(UC_ARM_REG_LR, RETURN_SENTINEL | 1)
        uc.reg_write(UC_ARM_REG_XPSR, 1 << 24)          # Thumb state, flags clear
        self._error = None
        try:
            uc.emu_start(address | 1, RETURN_SENTINEL, count=MAX_INSTRUCTIONS)
        except UcError as exc:
            if self._error is None:
                pc = uc.reg_read(UC_ARM_REG_PC)
                raise RuntimeError(f"emulation fault at pc {pc:#x}: {exc}") from exc
        if self._error is not None:
            err, self._error = self._error, None
            raise err
        pc = uc.reg_read(UC_ARM_REG_PC) & ~1
        if pc != RETURN_SENTINEL:
            raise RuntimeError(f"call to {address:#x} did not return (stopped at {pc:#x})")
        return CallResult(return_value=uc.reg_read(UC_ARM_REG_R0))


@dataclass
class HarnessAllocator:
    """Firmware malloc/free shim with leak, double-free and failure injection."""
    fail_after: int = None          # successful allocations allowed before failing
    attempts: list = field(default_factory=list)
    live: dict = field(default_factory=dict)
    invalid_frees: list = field(default_factory=list)
    successes: int = 0

    def allocate(self, harness, size, kind="malloc"):
        self.attempts.append((kind, size))
        if self.fail_after is not None and self.successes >= self.fail_after:
            return 0
        ptr = harness.allocate_heap(size)
        self.live[ptr] = size
        self.successes += 1
        return ptr

    def free(self, harness, ptr):
        if ptr == 0:
            return None
        if ptr not in self.live:
            self.invalid_frees.append(ptr)
            return None
        size = self.live.pop(ptr)
        harness.uc.mem_write(ptr, b"\xDD" * size)        # poison freed memory
        return None
