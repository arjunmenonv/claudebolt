---
name: New backend proposal
about: Propose support for a new GPU compiler or DSL
labels: enhancement
---

## Compiler / DSL

Name, target architecture(s), and how a user invokes it (CLI binary vs Python JIT script).

## Available IR & binary outputs

List pass-dump flags/hooks, final IR/asm stages, debug-info format, and resource/disassembly tools.

## Sample fixture

Can you provide a small real pass dump + final asm/disasm snippet to check into `tests/fixtures/`?

See [`guides/AddingABackend.md`](../../guides/AddingABackend.md) for the backend checklist.
