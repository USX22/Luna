"""Structural self (E7): a self that comes from structure, not from instructions.

Gus's hypothesis: the self is in the STRUCTURE, the structure is built by context, and the
context the system generates keeps rebuilding the structure (a loop). This package tests
it on CPU, without a language model:

- `mundo`: a synthetic world with latent concepts and planted contradictions.
- `nucleos`: the structural agent (memory nuclei with inherited state, bridge nuclei born
  from co-activation + unresolved contradiction, lateral inhibition, pruning that archives).
- `control`: the constitution agent (Luna today: fixed constitution + self-model updated by
  reflection + flat episodic memory). This is the control group.
- `accion` (E8): acting and conditioning, a common base of rewards, and self nuclei
  born by the bridge rule that predict the agent's own responses and enter its choices.
- `metricas`: measures that separate "structural self" from "self by instructions".
- `fuente_memoria`: runs the structural agent on Luna's real memory (local only).
"""
