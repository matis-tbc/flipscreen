"""Portable stand-in executables for tests (POSIX shell script or Windows .cmd)."""
import os
import sys
from pathlib import Path


def fake_exe(path: Path, lines, exit_code: int) -> Path:
    """An executable that runs `lines` (echo TEXT, append FILE TEXT, sleep SECONDS) and exits."""
    if os.name == "nt":
        exe = path.with_suffix(".cmd")
        body = ["@echo off"]
        for ln in lines:
            if ln[0] == "append":
                body.append(f"echo {ln[2]}>> \"{ln[1]}\"")
            elif ln[0] == "sleep":
                body.append(f"ping -n {int(ln[1]) + 1} 127.0.0.1 >nul")
            else:
                body.append(f"echo {ln[1]}")
        body.append(f"exit /b {exit_code}")
        exe.write_text("\r\n".join(body) + "\r\n")
        return exe
    body = ["#!/bin/sh"]
    for ln in lines:
        if ln[0] == "append":
            body.append(f"echo {ln[2]} >> '{ln[1]}'")
        elif ln[0] == "sleep":
            body.append(f"sleep {int(ln[1])}")
        else:
            body.append(f"echo {ln[1]}")
    body.append(f"exit {exit_code}")
    path.write_text("\n".join(body) + "\n")
    path.chmod(0o755)
    return path


def sleeper_cmd(seconds: int = 30):
    return [sys.executable, "-c", f"import time; time.sleep({seconds})"]
