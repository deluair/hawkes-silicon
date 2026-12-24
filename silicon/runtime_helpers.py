"""Reusable raw ARM64 machine-code XNU syscall runtime routines (zero libc, zero libm).

Direct macOS arm64 XNU BSD kernel traps (`svc #0x80`):
  - SYS_exit (1), SYS_read (3), SYS_write (4), SYS_open (5), SYS_close (6),
    SYS_munmap (73), SYS_mmap (197), SYS_ftruncate (201),
    SYS_stat64 (338), SYS_fstat64 (339).

Security & TOCTOU hardening:
  1. Private Input Copy (NO mutable file-backed mmap TOCTOU): reads input file via
     EINTR-safe `SYS_read` loop into a private anonymous `MAP_PRIVATE | MAP_ANON`
     buffer and closes `fd_in` before validation or compute. Detects concurrent
     truncation or growth cleanly.
  2. TOCTOU-free `(st_dev, st_ino)` input==output aliasing guard: opens output
     WITHOUT `O_TRUNC` (`O_WRONLY | O_CREAT`), runs `fstat64` on `fd_out` (failing
     closed on error), verifies `(st_dev, st_ino)` != input `(st_dev, st_ino)`, and
     ONLY THEN invokes `ftruncate(fd_out, 0)` on the verified descriptor.
"""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm

SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_STAT64 = 338
SYS_FSTAT64 = 339

EINTR = 4

PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
O_WRONLY_CREAT = 0x0201  # O_WRONLY (0x1) | O_CREAT (0x200) — intentionally NO O_TRUNC
FILE_MODE_644 = 0o644

# macOS arm64 `struct stat` layout (144 bytes):
STAT_SIZE = 144
STAT_OFF_DEV = 0    # dev_t (4 bytes)
STAT_OFF_INO = 8    # ino_t (8 bytes)
STAT_OFF_SIZE = 96  # off_t (8 bytes)

MAX_INPUT_BYTES = 256 * 1024 * 1024  # 256 MiB ceiling


def emit_exit(asm: Arm64Asm, code: int = 0) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_mmap_anon(asm: Arm64Asm, size_reg: int, dst_reg: int, err_code: int = 6) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap.

    Clobbers x0-x5, x16. Exits with `err_code` if carry flag is set.
    """
    asm.movz(0, 0)
    if size_reg != 1:
        asm.mov(1, size_reg)
    asm.movz(2, PROT_READ | PROT_WRITE)
    asm.movz(3, MAP_PRIVATE | MAP_ANON)
    asm.movn(4, 0)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_lbl = f"_mmap_anon_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, err_code)
    asm.label(ok_lbl)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_open_read_private_copy_subroutine(
    asm: Arm64Asm, fn_label: str = "_open_read_private"
) -> None:
    """Open input O_RDONLY, fstat64, fast-fail alias check, and read into a private anonymous RAM buffer.

    Eliminates mutable file-backed mmap TOCTOU: closes `fd_in` immediately after reading
    exact `st_size` bytes + 1-byte EOF verification probe.

    Input:  x0 = in_path_ptr, x1 = out_path_ptr, x2 = min_size, x3 = dev_ino_out_ptr (16B)
    Output: x0 = priv_buf_ptr, x1 = file_size; writes [x3+0]=st_dev (u64), [x3+8]=st_ino (u64)
    Preserves x19-x28, FP, LR.
    Exit codes:
      2 = open / fstat64 / size bounds / read failure / concurrent size change
      6 = anonymous mmap allocation failure
      7 = static input == output aliasing detected (authoritative post-open check also runs in _write_file)
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 352)  # [SP,#16..159]=st_in, [SP,#176..319]=st_out, [SP,#320]=eof_probe

    asm.mov(14, 0)  # x14 = in_path_ptr
    asm.mov(9, 1)   # x9 = out_path_ptr
    asm.mov(10, 2)  # x10 = min_size
    asm.mov(15, 3)  # x15 = dev_ino_out_ptr

    # 1. open(in_path, O_RDONLY, 0) with EINTR retry
    open_retry = f"{fn_label}_open_retry"
    ok_open = f"{fn_label}_open_ok"
    asm.label(open_retry)
    asm.mov(0, 14)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", ok_open)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", open_retry)
    emit_exit(asm, 2)
    asm.label(ok_open)
    asm.mov(11, 0)  # x11 = fd_in

    # 2. fstat64(fd_in, &st_in) with EINTR retry
    fstat_retry = f"{fn_label}_fstat_retry"
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.label(fstat_retry)
    asm.mov(0, 11)
    asm.add_imm(1, SP, 16)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    asm.b_cond("cc", ok_fstat)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", fstat_retry)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_fstat)

    # Save (st_dev, st_ino) for authoritative post-open fstat64 check in _write_file
    asm.ldr_w(12, SP, 16 + STAT_OFF_DEV)
    asm.str(12, 15, 0)
    asm.ldr(12, SP, 16 + STAT_OFF_INO)
    asm.str(12, 15, 8)

    # 3. Early static alias fast-fail
    asm.mov(0, 9)
    asm.add_imm(1, SP, 176)
    asm.movz(16, SYS_STAT64)
    asm.svc(0x80)
    no_alias = f"{fn_label}_no_alias"
    asm.b_cond("cs", no_alias)
    asm.ldr_w(12, SP, 16 + STAT_OFF_DEV)
    asm.ldr_w(13, SP, 176 + STAT_OFF_DEV)
    asm.cmp(12, 13)
    asm.b_cond("ne", no_alias)
    asm.ldr(12, SP, 16 + STAT_OFF_INO)
    asm.ldr(13, SP, 176 + STAT_OFF_INO)
    asm.cmp(12, 13)
    asm.b_cond("ne", no_alias)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 7)

    asm.label(no_alias)
    # 4. Validate st_size in [min_size, MAX_INPUT_BYTES]
    asm.ldr(12, SP, 16 + STAT_OFF_SIZE)  # x12 = file_size
    asm.cmp(12, 10)
    size_ge = f"{fn_label}_size_ge"
    asm.b_cond("hs", size_ge)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(size_ge)

    asm.mov_imm64(13, MAX_INPUT_BYTES)
    asm.cmp(12, 13)
    size_ok = f"{fn_label}_size_ok"
    asm.b_cond("ls", size_ok)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(size_ok)

    # 5. Allocate private anonymous buffer of size file_size (clobbers x0-x5, x16; preserves x9-x15)
    emit_mmap_anon(asm, 12, 13, err_code=6)  # x13 = priv_buf_ptr

    # 6. EINTR-safe full read loop: x14 = cur_ptr, x15 = remaining
    asm.mov(14, 13)
    asm.mov(15, 12)
    rd_loop = f"{fn_label}_rd_loop"
    rd_ok = f"{fn_label}_rd_ok"
    rd_done = f"{fn_label}_rd_done"
    rd_fail = f"{fn_label}_rd_fail"
    asm.label(rd_loop)
    asm.cbz(15, rd_done)
    asm.mov(0, 11)
    asm.mov(1, 14)
    asm.mov(2, 15)
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    asm.b_cond("cc", rd_ok)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", rd_loop)
    asm.b(rd_fail)
    asm.label(rd_ok)
    asm.cbz(0, rd_fail)  # Unexpected EOF (concurrent truncation)
    asm.add(14, 14, 0)
    asm.sub(15, 15, 0)
    asm.b(rd_loop)

    asm.label(rd_done)
    # 7. 1-byte EOF probe to ensure file did not grow concurrently
    eof_retry = f"{fn_label}_eof_retry"
    eof_ok = f"{fn_label}_eof_ok"
    asm.label(eof_retry)
    asm.mov(0, 11)
    asm.add_imm(1, SP, 320)
    asm.movz(2, 1)
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    asm.b_cond("cc", eof_ok)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", eof_retry)
    asm.b(rd_fail)
    asm.label(eof_ok)
    asm.cbnz(0, rd_fail)  # File grew concurrently!

    # 8. Close fd_in immediately and check close() return status
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    close_in_ok = f"{fn_label}_close_in_ok"
    asm.b_cond("cc", close_in_ok)
    emit_exit(asm, 2)
    asm.label(close_in_ok)

    asm.mov(0, 13)
    asm.mov(1, 12)
    asm.add_imm(SP, SP, 352)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(rd_fail)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)


def emit_write_file_subroutine(asm: Arm64Asm, fn_label: str = "_write_file") -> None:
    """Open output WITHOUT O_TRUNC, fstat64 fd_out (fail closed), verify != (in_dev, in_ino),
    then ftruncate(fd_out, 0) and write full buffer in an EINTR + partial-write-safe loop.

    Input:  x0 = path_ptr, x1 = buf_ptr, x2 = total_len, x3 = in_dev, x4 = in_ino
    Preserves x19-x28, FP, LR.
    Exits: 4 on open/fstat64 failure, 7 on aliasing (without truncating!), 5 on ftruncate/write failure.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 160)  # [SP, #16..159] = st_out

    asm.mov(14, 0)  # out_path_ptr
    asm.mov(9, 1)   # cur_ptr
    asm.mov(10, 2)  # rem
    asm.mov(12, 3)  # in_dev
    asm.mov(13, 4)  # in_ino

    # open(out_path, O_WRONLY | O_CREAT, 0644) — NO O_TRUNC! Retry on EINTR.
    open_retry = f"{fn_label}_open_retry"
    ok_open = f"{fn_label}_open_ok"
    asm.label(open_retry)
    asm.mov(0, 14)
    asm.movz(1, O_WRONLY_CREAT)
    asm.movz(2, FILE_MODE_644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", ok_open)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", open_retry)
    emit_exit(asm, 4)
    asm.label(ok_open)
    asm.mov(11, 0)  # fd_out

    # fstat64(fd_out, &st_out) — FAIL CLOSED on error (never truncate!)
    fstat_retry = f"{fn_label}_fstat_retry"
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.label(fstat_retry)
    asm.mov(0, 11)
    asm.add_imm(1, SP, 16)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    asm.b_cond("cc", ok_fstat)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", fstat_retry)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 4)
    asm.label(ok_fstat)

    # Compare (st_out.st_dev, st_out.st_ino) against (in_dev, in_ino) BEFORE ftruncate!
    no_alias = f"{fn_label}_no_alias"
    asm.ldr_w(14, SP, 16 + STAT_OFF_DEV)
    asm.cmp(14, 12)
    asm.b_cond("ne", no_alias)
    asm.ldr(15, SP, 16 + STAT_OFF_INO)
    asm.cmp(15, 13)
    asm.b_cond("ne", no_alias)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 7)

    asm.label(no_alias)
    # Now safe to ftruncate(fd_out, 0) on the verified descriptor! Retry on EINTR.
    ftrunc_retry = f"{fn_label}_ftrunc_retry"
    ok_ftrunc = f"{fn_label}_ftrunc_ok"
    asm.label(ftrunc_retry)
    asm.mov(0, 11)
    asm.movz(1, 0)
    asm.movz(16, SYS_FTRUNCATE)
    asm.svc(0x80)
    asm.b_cond("cc", ok_ftrunc)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", ftrunc_retry)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)
    asm.label(ok_ftrunc)

    # Partial-write + EINTR-safe write loop
    loop_lbl = f"{fn_label}_loop"
    done_lbl = f"{fn_label}_done"
    ok_w = f"{fn_label}_w_ok"
    w_nz = f"{fn_label}_w_nz"
    asm.label(loop_lbl)
    asm.cbz(10, done_lbl)
    asm.mov(0, 11)
    asm.mov(1, 9)
    asm.mov(2, 10)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b_cond("cc", ok_w)
    asm.cmp_imm(0, EINTR)
    asm.b_cond("eq", loop_lbl)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)

    asm.label(ok_w)
    asm.cbnz(0, w_nz)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)

    asm.label(w_nz)
    asm.add(9, 9, 0)
    asm.sub(10, 10, 0)
    asm.b(loop_lbl)

    asm.label(done_lbl)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    close_out_ok = f"{fn_label}_close_out_ok"
    asm.b_cond("cc", close_out_ok)
    emit_exit(asm, 5)
    asm.label(close_out_ok)

    asm.add_imm(SP, SP, 160)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
