"""Operating-system confinement of agent code with Linux Landlock.

The interpreter audit hook in `executor.py` refuses ordinary access to a denied path but runs inside the process it
restricts. Landlock is enforced by the kernel: once `confine` has run, the process and every thread or child it creates
can open only the paths granted here, and the restriction cannot be lifted from inside the process. Everything not
granted is refused, including the benchmark folder, the answer key, the serving key, other users' files and the
environment of other processes.

Requires Linux 5.13 or later with Landlock enabled (`cat /sys/kernel/security/lsm` lists `landlock`). `abi_version`
returns 0 when it is not available, and the closed runner refuses to start in that case.
"""
from __future__ import annotations

import ctypes
import os
import struct

SYS_CREATE, SYS_ADD, SYS_RESTRICT = 444, 445, 446      # x86_64 and aarch64
CREATE_VERSION = 1
RULE_PATH_BENEATH = 1
PR_SET_NO_NEW_PRIVS = 38

EXEC, WRITE, READ_FILE, READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
REMOVE_DIR, REMOVE_FILE, MAKE_CHAR, MAKE_DIR, MAKE_REG = 1 << 4, 1 << 5, 1 << 6, 1 << 7, 1 << 8
MAKE_SOCK, MAKE_FIFO, MAKE_BLOCK, MAKE_SYM, REFER, TRUNCATE, IOCTL_DEV = 1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 13, 1 << 14, 1 << 15
NET_BIND_TCP, NET_CONNECT_TCP = 1 << 0, 1 << 1

READ = READ_FILE | READ_DIR
READ_EXEC = READ | EXEC
READ_WRITE = READ | WRITE | REMOVE_DIR | REMOVE_FILE | MAKE_DIR | MAKE_REG | MAKE_SYM | TRUNCATE
FILE_RIGHTS = EXEC | WRITE | READ_FILE | TRUNCATE | IOCTL_DEV      # rights that Landlock accepts on a file, not a directory

SYSTEM_READ = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc", "/sys/devices/system/cpu", "/sys/kernel/mm/transparent_hugepage")
PROC_FILES = ("/proc/cpuinfo", "/proc/meminfo", "/proc/stat", "/proc/self", "/proc/thread-self", "/proc/sys/vm/overcommit_memory",
              "/proc/sys/kernel/osrelease", "/proc/sys/kernel/random")
DEV_READ = ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random")


def _libc():
    return ctypes.CDLL(None, use_errno=True)


def abi_version() -> int:
    """Landlock ABI version of the running kernel, 0 when Landlock is unavailable."""
    try:
        v = _libc().syscall(SYS_CREATE, None, 0, CREATE_VERSION)
    except Exception:
        return 0
    return int(v) if v > 0 else 0


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _handled(abi: int) -> tuple[int, int]:
    fs = (1 << 13) - 1                                  # ABI 1: bits 0 to 12
    if abi >= 2:
        fs |= REFER
    if abi >= 3:
        fs |= TRUNCATE
    if abi >= 5:
        fs |= IOCTL_DEV
    net = (NET_BIND_TCP | NET_CONNECT_TCP) if abi >= 4 else 0
    return fs, net


def confine(read_exec=(), read=(), read_write=(), read_files=(), write_files=(), block_tcp: bool = True) -> int:
    """Restrict the calling process. Paths that do not exist are skipped. Returns the ABI version used.

    read_exec    directories readable and executable beneath (interpreter prefixes, system libraries)
    read         directories readable beneath
    read_write   directories readable and writable beneath (the run's own working folder)
    read_files   single files readable (the run's own task file, selected /proc and /dev entries)
    write_files  single files writable
    """
    lib = _libc()
    abi = abi_version()
    if abi < 1:
        raise OSError("Landlock is not available on this kernel")
    fs, net = _handled(abi)
    size = 8 if abi < 4 else 16
    attr = struct.pack("=QQ", fs, net if block_tcp else 0)[:size]
    fd = lib.syscall(SYS_CREATE, attr, ctypes.c_size_t(size), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")
    try:
        def grant(path, rights):
            p = os.fspath(path)
            if not os.path.exists(p):
                return
            if not os.path.isdir(p):
                rights &= FILE_RIGHTS
            rights &= fs
            pfd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = _PathBeneath(rights, pfd)
                if lib.syscall(SYS_ADD, fd, RULE_PATH_BENEATH, ctypes.byref(rule), 0) != 0:
                    raise OSError(ctypes.get_errno(), f"landlock_add_rule failed for {p}")
            finally:
                os.close(pfd)

        for p in read_exec:
            grant(p, READ_EXEC)
        for p in read:
            grant(p, READ)
        for p in read_write:
            grant(p, READ_WRITE)
        for p in read_files:
            grant(p, READ_FILE)
        for p in write_files:
            grant(p, READ_FILE | WRITE | TRUNCATE)
        if lib.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
        if lib.syscall(SYS_RESTRICT, fd, 0) != 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    finally:
        os.close(fd)
    return abi


def confine_agent(workdir, task_path, roots) -> int:
    """The grant used for agent code: read and execute beneath `roots` (the interpreter prefixes and the `arbiter` package
    folder) and the system libraries; read and write its own working folder; read its own task file and its own /proc
    entries; nothing else, and no TCP."""
    return confine(
        read_exec=[*roots, *SYSTEM_READ[:5]],
        read=[*SYSTEM_READ[5:]],
        read_write=[workdir],
        read_files=[task_path, *PROC_FILES, *DEV_READ],
    )
