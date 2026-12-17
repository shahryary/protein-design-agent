"""Normalize single-target and panel specifications. A panel associates each
structure with a role and projects its design member onto the legacy fields.
"""
from __future__ import annotations
import os
import re
from dataclasses import dataclass, field

POSITIVE, NEGATIVE = "positive", "negative"
VALID_ROLES = {POSITIVE, NEGATIVE}

# Flat keys a legacy single-target spec uses for the structure being designed against.
_LEGACY_MEMBER_KEYS = {
    "pdb": "target_pdb", "chain": "target_chain", "region": "region",
    "hotspots": "hotspots", "target_range": "target_range",
}


class TargetSpecError(ValueError):
    """A panel that would silently design against the wrong thing."""


@dataclass
class PanelMember:
    id: str
    role: str
    pdb: str
    chain: str = "A"
    region: str | None = None
    hotspots: list = field(default_factory=list)
    target_range: str | None = None
    target_msa: str | None = None     # this member's own .a3m (see note in as_flat)

    @property
    def is_positive(self) -> bool:
        return self.role == POSITIVE

    def as_flat(self) -> dict:
        """This member expressed in the flat legacy key names."""
        out = {"target_pdb": self.pdb, "target_chain": self.chain}
        if self.region:
            out["region"] = self.region
        if self.hotspots:
            out["hotspots"] = list(self.hotspots)
        if self.target_range:
            out["target_range"] = self.target_range
        if self.target_msa:
            # Per-member, because each ortholog in a cross-reactivity panel has its own
            # alignment. Sharing one a3m across members would hand every prediction the
            # same evolutionary signal and quietly flatten the comparison.
            out["target_msa"] = self.target_msa
        return out


@dataclass
class TargetPanel:
    name: str
    members: list[PanelMember]
    design_against: str
    raw: dict = field(default_factory=dict)
    conditions: dict = field(default_factory=dict)

    # ---- views -----------------------------------------------------------
    @property
    def positives(self) -> list[PanelMember]:
        return [m for m in self.members if m.is_positive]

    @property
    def negatives(self) -> list[PanelMember]:
        return [m for m in self.members if not m.is_positive]

    @property
    def design_member(self) -> PanelMember:
        return self.by_id(self.design_against)

    @property
    def is_single(self) -> bool:
        return len(self.members) == 1

    def by_id(self, member_id: str) -> PanelMember:
        for m in self.members:
            if m.id == member_id:
                return m
        raise TargetSpecError(
            f"no panel member '{member_id}' (have: {', '.join(m.id for m in self.members)})")

    def as_design_spec(self) -> dict:
        """The spec handed to skills: legacy flat keys projected from the design member.

        Generation-side skills read `target_pdb` / `target_chain` / `region` / `hotspots`
        exactly as before and never learn about the panel. Evaluation-side skills read
        `panel` and fan out over it.
        """
        spec = dict(self.raw)
        spec.update(self.design_member.as_flat())
        spec["panel"] = [
            {"id": m.id, "role": m.role, "pdb": m.pdb, "chain": m.chain,
             "region": m.region, "hotspots": list(m.hotspots),
             "target_range": m.target_range, "target_msa": m.target_msa}
            for m in self.members
        ]
        spec["design_against"] = self.design_against
        if self.conditions:
            spec["conditions"] = dict(self.conditions)
        return spec

    def summary(self) -> str:
        pos = ", ".join(m.id for m in self.positives) or "-"
        neg = ", ".join(m.id for m in self.negatives) or "-"
        line = (f"{self.name}: design_against={self.design_against} | "
                f"positives=[{pos}] negatives=[{neg}]")
        if self.conditions:
            line += f" | conditions={self.conditions}"
        return line


def load_panel(spec: dict, *, require_files: bool = False) -> TargetPanel:
    """Normalise a target spec (panel or legacy single-target) into a TargetPanel."""
    if not isinstance(spec, dict):
        raise TargetSpecError("target spec must be a mapping")
    name = spec.get("name", "unnamed")
    raw_panel = spec.get("panel")

    if raw_panel is None:
        members = [_legacy_member(spec)]
        design_against = members[0].id
    else:
        members = _parse_panel(raw_panel, name)
        design_against = spec.get("design_against") or _default_design_target(members, name)

    panel = TargetPanel(name=name, members=members, design_against=design_against,
                        raw=dict(spec), conditions=dict(spec.get("conditions") or {}))
    _validate(panel, require_files=require_files)
    return panel


def _legacy_member(spec: dict) -> PanelMember:
    pdb = spec.get("target_pdb")
    if not pdb:
        raise TargetSpecError(
            "target spec has neither `panel` nor `target_pdb` — nothing to design against")
    return PanelMember(id=spec.get("target_id", "primary"), role=POSITIVE, pdb=pdb,
                       chain=spec.get("target_chain", "A"), region=spec.get("region"),
                       hotspots=list(spec.get("hotspots") or []),
                       target_range=spec.get("target_range"),
                       target_msa=spec.get("target_msa"))


def _parse_panel(raw_panel, name: str) -> list[PanelMember]:
    """Accept either a mapping {id: {...}} or a list [{id: ..., ...}]."""
    if isinstance(raw_panel, dict):
        items = [(mid, dict(body or {})) for mid, body in raw_panel.items()]
    elif isinstance(raw_panel, list):
        items = []
        for i, body in enumerate(raw_panel):
            if not isinstance(body, dict):
                raise TargetSpecError(f"{name}: panel entry {i} is not a mapping")
            body = dict(body)
            mid = body.pop("id", None)
            if not mid:
                raise TargetSpecError(f"{name}: panel entry {i} has no `id`")
            items.append((mid, body))
    else:
        raise TargetSpecError(f"{name}: `panel` must be a mapping or a list")

    if not items:
        raise TargetSpecError(f"{name}: `panel` is empty")

    members = []
    for mid, body in items:
        role = str(body.get("role", POSITIVE)).lower()
        if role not in VALID_ROLES:
            raise TargetSpecError(
                f"{name}: member '{mid}' has role '{role}'; expected one of "
                f"{sorted(VALID_ROLES)}")
        pdb = body.get("pdb") or body.get("target_pdb")
        if not pdb:
            raise TargetSpecError(f"{name}: member '{mid}' has no `pdb`")
        members.append(PanelMember(
            id=str(mid), role=role, pdb=pdb,
            chain=body.get("chain", body.get("target_chain", "A")),
            region=body.get("region"),
            hotspots=list(body.get("hotspots") or []),
            target_range=body.get("target_range"),
            target_msa=body.get("target_msa")))
    return members


def _default_design_target(members: list[PanelMember], name: str) -> str:
    positives = [m for m in members if m.is_positive]
    if not positives:
        raise TargetSpecError(f"{name}: panel has no positive member to design against")
    return positives[0].id


def validate_id(value: str, kind: str) -> None:
    """IDs are used as single file names and as parts of command arguments."""
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", value):
        raise TargetSpecError(f"Invalid {kind} ID: {value!r}")


def _validate(panel: TargetPanel, *, require_files: bool) -> None:
    name = panel.name
    ids = [m.id for m in panel.members]
    for mid in ids:
        validate_id(mid, "panel member")
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise TargetSpecError(f"{name}: duplicate panel member id(s): {sorted(dupes)}")

    if not panel.positives:
        raise TargetSpecError(
            f"{name}: panel has no positive member — there is nothing to bind")

    member = panel.by_id(panel.design_against)          # raises if unknown
    if not member.is_positive:
        raise TargetSpecError(
            f"{name}: design_against='{panel.design_against}' is a NEGATIVE member. "
            f"Generation would be conditioned on a structure the binder must avoid.")

    # Only absolute input paths can be translated for container execution.
    relative = [f"{m.id} -> {m.pdb}" for m in panel.members if not os.path.isabs(m.pdb)]
    if relative:
        raise TargetSpecError(
            f"{name}: panel PDB path(s) must be ABSOLUTE, got relative: "
            f"{'; '.join(relative)}. A relative path resolves on the host but not inside "
            f"the container, so generation fails at runtime, not here.")

    if require_files:
        missing = [f"{m.id} -> {m.pdb}" for m in panel.members
                   if not os.path.exists(m.pdb)]
        if missing:
            raise TargetSpecError(f"{name}: panel PDB(s) not found: {'; '.join(missing)}")
