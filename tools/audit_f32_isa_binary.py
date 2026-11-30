#!/usr/bin/env python3
"""Audit x86-64 release binaries to verify native F32 AVX helpers use AVX only."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TARGETS = (
    "bml_kernels::native_f32::project_avx_rows",
    "bml_kernels::native_f32::PackedHead::vector",
)
REQUIRED_MNEMONICS = {"vmulpd", "vaddpd"}
FMA_RE = re.compile(
    r"^vfn?(?:madd|msub|maddsub|msubadd)(?:132|213|231)?(?:pd|ps|sd|ss)$"
)
AVX2_ONLY_RE = re.compile(
    r"^(?:v?pgather|vgather|vperm(?:q|pd|d|ps|2i128)|vpblendd|vpbroadcast|"
    r"vpsllv|vpsrlv|vpsrav|vpmaskmov|vextracti128|vinserti128|vpmov(?:sx|zx))"
)


def run(args, env=None):
    return subprocess.check_output(args, cwd=ROOT, text=True, env=env)


def validate_elf64_x86_64(binary_bytes):
    if len(binary_bytes) < 64:
        raise ValueError("Truncated ELF header")
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", binary_bytes)
    if header[0][:6] != b"\x7fELF\x02\x01" or header[2] != 62:
        raise ValueError("Only ELF64 little-endian x86-64 binaries are supported")


def parse_symbols(nm_output):
    symbols = {}
    for line in nm_output.splitlines():
        fields = line.split(maxsplit=3)
        if len(fields) == 4 and fields[2].lower() == "t":
            address = int(fields[0], 16)
            size = int(fields[1], 16)
            name = fields[3]
            symbols.setdefault(name, []).append((address, size))
    return symbols


def canonical_symbol_name(name):
    cleaned = re.sub(r"\.llvm\.[0-9a-fA-F]+$", "", name)
    cleaned = re.sub(r"::h[0-9a-fA-F]{16}$", "", cleaned)
    cleaned = re.sub(r"^<([^<>]+)>::", r"\1::", cleaned)
    return cleaned


def resolve_symbol(symbols, target):
    canonical_target = canonical_symbol_name(target)
    matches = []
    for name, locations in symbols.items():
        if canonical_symbol_name(name) == canonical_target:
            for address, size in locations:
                matches.append((name, address, size))
    if not matches:
        raise ValueError(f"Missing required symbol in binary: {target}")
    if len(matches) != 1:
        names = [item[0] for item in matches]
        raise ValueError(f"Ambiguous symbol match for {target}: {names}")
    return matches[0]


def parse_function_instructions(disassembly, demangled_name, start, size):
    header_pattern = re.compile(
        r"^([0-9a-f]+) <" + re.escape(demangled_name) + r">:\n(.*?)(?=\n[0-9a-f]+ <|\Z)",
        re.M | re.S,
    )
    match = header_pattern.search(disassembly)
    if match is None or int(match.group(1), 16) != start:
        raise ValueError(
            f"Missing or misaligned disassembly for symbol: {demangled_name}"
        )
    instructions = []
    for line in match.group(2).splitlines():
        item = re.match(r"^\s*([0-9a-f]+):\s+([a-z][a-z0-9]*)\b(.*)$", line)
        if item:
            address = int(item.group(1), 16)
            if start <= address < start + size:
                instructions.append(
                    (address, item.group(2), item.group(3).strip())
                )
    if not instructions or instructions[0][0] != start:
        raise ValueError(f"Empty or misaligned instruction body for {demangled_name}")
    return instructions


def audit_symbol(disassembly, symbols, target):
    name, start, size = resolve_symbol(symbols, target)
    if size <= 0:
        raise ValueError(f"Zero-sized symbol: {name}")
    instructions = parse_function_instructions(disassembly, name, start, size)
    counts = {}
    fma_hits = []
    avx2_hits = []
    avx_vector_ops = []
    for address, mnemonic, operands in instructions:
        counts[mnemonic] = counts.get(mnemonic, 0) + 1
        if FMA_RE.match(mnemonic):
            fma_hits.append(
                {"address": hex(address), "mnemonic": mnemonic, "operands": operands}
            )
        if AVX2_ONLY_RE.match(mnemonic):
            avx2_hits.append(
                {"address": hex(address), "mnemonic": mnemonic, "operands": operands}
            )
        if mnemonic.startswith("v"):
            avx_vector_ops.append(mnemonic)
    missing = sorted(REQUIRED_MNEMONICS - set(counts))
    if missing:
        raise ValueError(
            f"Symbol {name} missing required AVX arithmetic mnemonics: {missing}"
        )
    if fma_hits:
        raise ValueError(
            f"Forbidden FMA instruction(s) found in exact AVX helper {name}: {fma_hits}"
        )
    if avx2_hits:
        raise ValueError(
            f"Unexpected AVX2-only instruction(s) found in AVX helper {name}: {avx2_hits}"
        )
    return {
        "target": target,
        "symbol": name,
        "address": hex(start),
        "bytes": size,
        "instruction_count": len(instructions),
        "required_mnemonics_present": sorted(REQUIRED_MNEMONICS),
        "avx_mnemonics": sorted(set(avx_vector_ops)),
        "fma_instructions": fma_hits,
        "avx2_only_instructions": avx2_hits,
        "mnemonic_counts": dict(sorted(counts.items())),
    }


def audit_disassembly(binary_bytes, nm_output, objdump_output, targets=TARGETS):
    validate_elf64_x86_64(binary_bytes)
    symbols = parse_symbols(nm_output)
    audited = [audit_symbol(objdump_output, symbols, target) for target in targets]
    return {
        "isa_classification": "avx-only",
        "avx2_required": False,
        "fma_detected": False,
        "symbols": audited,
    }


def build_bml_model():
    env = os.environ.copy()
    env["RUSTFLAGS"] = ""
    env["CARGO_ENCODED_RUSTFLAGS"] = "-Ctarget-cpu=x86-64\x1f-Ctarget-feature=-fma"
    env["CARGO_PROFILE_RELEASE_STRIP"] = "none"
    messages = run(
        [
            "cargo",
            "build",
            "-p",
            "bml-inference",
            "--bin",
            "bml-model",
            "--release",
            "--locked",
            "--message-format=json",
        ],
        env=env,
    )
    paths = []
    for line in messages.splitlines():
        message = json.loads(line)
        target = message.get("target", {})
        if (
            message.get("reason") == "compiler-artifact"
            and target.get("name") == "bml-model"
            and target.get("kind") == ["bin"]
            and message.get("executable")
        ):
            paths.append(Path(message["executable"]))
    if len(paths) != 1 or not paths[0].is_absolute():
        raise ValueError("Expected one absolute bml-model executable path from Cargo")
    return paths[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary",
        type=Path,
        help="Path to an existing unstripped x86-64 ELF binary (builds bml-model if omitted)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSON report path",
    )
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("ELF x86-64 instruction audit requires a Linux x86_64 host")
    binary = args.binary.resolve() if args.binary else build_bml_model()
    binary_bytes = binary.read_bytes()
    nm_output = run(["nm", "-S", "--defined-only", "--demangle", str(binary)])
    objdump_output = run(
        ["objdump", "-d", "--no-show-raw-insn", "--demangle", str(binary)]
    )
    result = audit_disassembly(binary_bytes, nm_output, objdump_output)
    report = {
        "scope": "Static x86-64 ELF disassembly audit of exact native F32 AVX helpers (OpenSpec native-f32-isa-backends/2.2)",
        "measured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "revision": run(["git", "rev-parse", "HEAD"]).strip(),
        "rustc": run(["rustc", "-Vv"]).strip(),
        "architecture": platform.machine(),
        "binary_name": binary.name,
        "binary_bytes": len(binary_bytes),
        "binary_sha256": hashlib.sha256(binary_bytes).hexdigest(),
        "build_flags": [
            "--release",
            "--locked",
            "-Ctarget-cpu=x86-64",
            "-Ctarget-feature=-fma",
            "CARGO_PROFILE_RELEASE_STRIP=none",
        ],
        **result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"f32 ISA audit passed ({report['isa_classification']}): "
        + ", ".join(s["symbol"] for s in result["symbols"])
    )


if __name__ == "__main__":
    main()
