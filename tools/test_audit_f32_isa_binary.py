import struct
import unittest

import audit_f32_isa_binary as audit


def fake_elf64(machine=62, elf_class=2, endian=1):
    ident = b"\x7fELF" + bytes([elf_class, endian, 1]) + b"\x00" * 9
    return struct.pack(
        "<16sHHIQQQIHHHHHH",
        ident,
        3,
        machine,
        1,
        0,
        64,
        0,
        0,
        64,
        56,
        0,
        64,
        0,
        0,
    )


VALID_NM = """\
0000000000001000 0000000000000020 t bml_kernels::native_f32::project_avx_rows::h1111111111111111
0000000000002000 0000000000000020 t bml_kernels::native_f32::PackedHead::vector::h2222222222222222
"""

VALID_OBJDUMP = """\
0000000000001000 <bml_kernels::native_f32::project_avx_rows::h1111111111111111>:
    1000:\tvbroadcastsd (%rdi),%ymm0
    1005:\tvcvtps2pd (%rsi),%ymm1
    100a:\tvmulpd %ymm1,%ymm0,%ymm1
    100e:\tvaddpd %ymm1,%ymm2,%ymm2
    1012:\tvzeroupper
    1015:\tretq

0000000000002000 <bml_kernels::native_f32::PackedHead::vector::h2222222222222222>:
    2000:\tvmovups (%rdi),%xmm0
    2004:\tvcvtps2pd %xmm0,%ymm0
    2009:\tvbroadcastsd (%rsi),%ymm1
    200e:\tvmulpd %ymm1,%ymm0,%ymm0
    2012:\tvaddpd %ymm0,%ymm2,%ymm2
    2016:\tvcvtpd2ps %ymm2,%xmm0
    201a:\tvmovups %xmm0,(%rdx)
    201e:\tretq
"""


class AuditF32IsaBinaryTests(unittest.TestCase):
    def test_accepts_avx_only_row_major_and_packed_helpers(self):
        result = audit.audit_disassembly(fake_elf64(), VALID_NM, VALID_OBJDUMP)
        self.assertEqual(result["isa_classification"], "avx-only")
        self.assertFalse(result["avx2_required"])
        self.assertFalse(result["fma_detected"])
        self.assertEqual(len(result["symbols"]), 2)
        for item in result["symbols"]:
            self.assertEqual(item["fma_instructions"], [])
            self.assertEqual(item["avx2_only_instructions"], [])
            self.assertIn("vmulpd", item["avx_mnemonics"])
            self.assertIn("vaddpd", item["avx_mnemonics"])

    def test_accepts_rust_v0_demangled_inherent_impl_names(self):
        v0_nm = (
            "0000000000001000 0000000000000020 t bml_kernels::native_f32::project_avx_rows\n"
            "0000000000002000 0000000000000020 t <bml_kernels::native_f32::PackedHead>::vector\n"
        )
        v0_objdump = (
            VALID_OBJDUMP.replace(
                "bml_kernels::native_f32::project_avx_rows::h1111111111111111",
                "bml_kernels::native_f32::project_avx_rows",
            ).replace(
                "bml_kernels::native_f32::PackedHead::vector::h2222222222222222",
                "<bml_kernels::native_f32::PackedHead>::vector",
            )
        )
        result = audit.audit_disassembly(fake_elf64(), v0_nm, v0_objdump)
        self.assertEqual(result["isa_classification"], "avx-only")
        self.assertEqual(
            [item["symbol"] for item in result["symbols"]],
            [
                "bml_kernels::native_f32::project_avx_rows",
                "<bml_kernels::native_f32::PackedHead>::vector",
            ],
        )

    def test_rejects_fma_instruction_in_exact_helper(self):
        with_fma = VALID_OBJDUMP.replace(
            "vmulpd %ymm1,%ymm0,%ymm1", "vfmadd231pd %ymm1,%ymm0,%ymm2"
        )
        with self.assertRaisesRegex(ValueError, "Forbidden FMA|missing required"):
            audit.audit_disassembly(fake_elf64(), VALID_NM, with_fma)

    def test_rejects_fma_even_when_vmulpd_and_vaddpd_also_exist(self):
        with_extra_fma = VALID_OBJDUMP.replace(
            "    1012:\tvzeroupper",
            "    1012:\tvfmadd231pd %ymm1,%ymm0,%ymm2\n    1017:\tvzeroupper",
        )
        with self.assertRaisesRegex(ValueError, "Forbidden FMA"):
            audit.audit_disassembly(fake_elf64(), VALID_NM, with_extra_fma)

    def test_rejects_avx2_only_gather_or_permute(self):
        for bad in [
            "vgatherdpd %ymm0,(%rdi,%xmm1,4),%ymm2",
            "vpermq $0xe4,%ymm0,%ymm1",
            "vpbroadcastd (%rdi),%ymm0",
        ]:
            injected = VALID_OBJDUMP.replace(
                "    201a:\tvmovups %xmm0,(%rdx)",
                f"    2019:\t{bad}\n    201d:\tvmovups %xmm0,(%rdx)",
            )
            with self.assertRaisesRegex(ValueError, "AVX2-only"):
                audit.audit_disassembly(fake_elf64(), VALID_NM, injected)

    def test_rejects_missing_required_symbol_or_arithmetic(self):
        no_packed = "\n".join(VALID_NM.splitlines()[:1]) + "\n"
        with self.assertRaisesRegex(ValueError, "Missing required symbol"):
            audit.audit_disassembly(fake_elf64(), no_packed, VALID_OBJDUMP)
        no_add = VALID_OBJDUMP.replace("vaddpd %ymm0,%ymm2,%ymm2", "vmovapd %ymm0,%ymm2")
        with self.assertRaisesRegex(ValueError, "missing required AVX arithmetic"):
            audit.audit_disassembly(fake_elf64(), VALID_NM, no_add)

    def test_rejects_non_x86_64_or_truncated_elf(self):
        with self.assertRaisesRegex(ValueError, "ELF64"):
            audit.audit_disassembly(fake_elf64(machine=183), VALID_NM, VALID_OBJDUMP)
        with self.assertRaisesRegex(ValueError, "Truncated ELF"):
            audit.audit_disassembly(b"\x7fELF", VALID_NM, VALID_OBJDUMP)


if __name__ == "__main__":
    unittest.main()
