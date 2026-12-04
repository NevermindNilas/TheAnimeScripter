"""The processing chain the user typed: one ``StageSpec`` per stage, in order.

The CLI/JSON side (``src/cli/stageOrder.py``) builds ``args.chain`` from the
typed stage flags and their values; the engine side (``planner.planChain``,
``initializeModels``, ``executor.Pipeline``) consumes it. Nothing else in the
run decides what a stage does: per-stage settings live here, never on the
global ``args.<stage>_method``-style attributes.

``--dedup`` is not a stage: it drops frames in a run of its own
(``src/dedup/standalone.py``). Only ``--smooth_dedup`` detects duplicates
inside the chain, as the smooth interpolate stage.

Settings keys per kind (all resolved: defaults, inheritance and validation are
done before a spec is built, so every key is always present):

- ``restore``: ``methods`` (tuple of str, run in sequence by one driver),
  ``strength`` (float, 0-3: temporalfix's strength, ignored by every other
  method; specs built elsewhere may omit it, so the engine reads it with a
  default of 2).
- ``upscale``: ``method`` (str), ``factor`` (int), ``customModel`` (str, "" if
  none), ``batch`` (int, 1-16 frames per model forward, 1 = frame by frame;
  the CLI resolves it to 1 where the method cannot batch; specs built
  elsewhere may omit it, so the engine reads it with a default of 1).
- ``interpolate``: ``method`` (str), ``factor`` (float), ``ensemble`` (bool),
  ``dynamicScale`` (bool), ``staticStep`` (bool), ``resample`` (int, 0-6
  midpoint passes ahead of the stage, 0 = off; the CLI allows it only on the
  first interpolation and never on the smooth one; specs built elsewhere may
  omit it, so the engine reads it with a default of 0). The smooth-dedup instance
  (``smooth=True``) also has ``detector`` (str), ``sens`` (float),
  ``threshold`` (float), ``maxSpan`` (int) and ``maxDiff`` (int, 0-255).
- ``resize``: ``target``, one of ``("size", width, height)``,
  ``("height", height)`` or ``("scale", factor)``. The planner turns it into
  concrete dimensions, because ``height`` and ``scale`` depend on the size the
  stage receives.
"""

from dataclasses import dataclass, field
from types import MappingProxyType

KINDS = ("restore", "upscale", "interpolate", "resize")


@dataclass(frozen=True)
class StageSpec:
    kind: str
    index: int  # 1-based occurrence of this kind in the chain
    settings: MappingProxyType = field(default_factory=lambda: MappingProxyType({}))
    smooth: bool = False  # interpolate only: the --smooth_dedup instance

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown stage kind: {self.kind!r}")
        if self.index < 1:
            raise ValueError(f"stage index must be 1 or more, got {self.index}")
        if self.smooth and self.kind != "interpolate":
            raise ValueError("only an interpolate stage can be the smooth-dedup one")
        if not isinstance(self.settings, MappingProxyType):
            object.__setattr__(self, "settings", MappingProxyType(dict(self.settings)))

    @property
    def id(self) -> str:
        """Unique within a chain. The first stage of a kind keeps the bare kind
        name, so a chain without repeats has the same unit names as before."""
        return self.kind if self.index == 1 else f"{self.kind}#{self.index}"

    def __getitem__(self, key):
        return self.settings[key]


__all__ = ["KINDS", "StageSpec"]
