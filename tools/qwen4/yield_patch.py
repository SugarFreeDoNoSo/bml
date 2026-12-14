"""Diagnostic build only. Avoid spinning with four graph threads on two vCPU."""
from pathlib import Path
import sys

source = Path(sys.argv[1])/"ggml/src/ggml-cpu/ggml-cpu.c"
text = source.read_text()
loop = """    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }"""
if text.count(loop)!=1:
    raise SystemExit("unexpected barrier implementation")
source.write_text(text.replace(loop,loop.replace("        ggml_thread_cpu_relax();",
    """        if (n_threads > 2) {
            sched_yield();
        } else {
            ggml_thread_cpu_relax();
        }""")))
