#!/usr/bin/env python3
"""Guard on the block-diagonal complex .a3m handed to ColabFold for target:binder folding.

This exists because of a real, expensive bug. `complex_a3m` emitted rows only for chains that
HAVE an alignment, on the assumption that the shared query line covered the rest. It does not:
ColabFold's `unserialize_msa` routes each row by how many chains carry residues in it, so the
query line ">101\\t102" (residues in BOTH chains) goes to the PAIRED msa, and only rows where a
single chain has residues reach the UNPAIRED msa -- which is what AlphaFold builds features
from. The de novo binder, having no a3m, contributed nothing and ended up with an empty MSA:

    ValueError: MSA 0 must contain at least one sequence.

The reason this was worth a test rather than a fix alone is the failure SHAPE. colabfold_batch
catches that per query, logs it, keeps going, and **exits 0**. Measured 2026-09-30: 6/6 probe
complexes failed and the SLURM job reported COMPLETED. In production `predict_complex` would
have written a success manifest with zero structures, and `--resume` would then have skipped
the step forever. Same family as the pilot/proteinmpnn no-op trap.

The routing rule below is reimplemented from `unserialize_msa` rather than imported, so this
is a ground-truth check and not the implementation agreeing with itself.
"""
from __future__ import annotations
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "skills", "colabfold"))
from colabfold_io import complex_a3m                      # noqa: E402

TARGET = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"              # 33 aa
BINDER = "GSDPEVRQLAEKMYKEAMKLAEEA"                        # 24 aa


def _route(a3m_path):
    """Split a block-diagonal a3m into per-chain UNPAIRED depths, as ColabFold does.

    Mirrors colabfold.batch.unserialize_msa: walk each row chain by chain, consuming
    `query_len` non-lowercase columns; a chain 'has amino acid' if any consumed column is not
    '-'. Rows with >1 such chain are PAIRED; rows with exactly one go to that chain's UNPAIRED
    msa. AlphaFold's make_msa_features runs on the unpaired msa, so an empty one is fatal.
    """
    lines = [l for l in open(a3m_path).read().splitlines() if l]
    assert lines[0].startswith("#"), f"missing cardinality header: {lines[0]!r}"
    lens_s, card_s = lines[0][1:].split("\t")
    lens = [int(x) for x in lens_s.split(",")]
    card = [int(x) for x in card_s.split(",")]
    unpaired = [0] * len(lens)
    paired = 0
    rows = []
    for i in range(1, len(lines), 2):
        header, seq = lines[i], lines[i + 1]
        has, pos = [], 0
        for L in lens:
            got, n = False, 0
            while pos < len(seq) and n < L:
                c = seq[pos]
                pos += 1
                if c.islower():
                    continue
                if c != "-":
                    got = True
                n += 1
            has.append(got)
        if sum(has) > 1:
            paired += 1
        else:
            for j, h in enumerate(has):
                if h:
                    unpaired[j] += 1
        rows.append((header, seq, has))
    return lens, card, unpaired, paired, rows


def _write(tmp):
    fasta = os.path.join(tmp, "in.fasta")
    with open(fasta, "w") as fh:
        fh.write(f">d1\n{TARGET}:{BINDER}\n")
    tgt = os.path.join(tmp, "t.a3m")
    with open(tgt, "w") as fh:                             # query + 3 homologues
        fh.write(f">query\n{TARGET}\n")
        for i in range(3):
            fh.write(f">hom{i}\n{TARGET[:-1]}A\n")
    out = os.path.join(tmp, "a3m")
    complex_a3m(fasta, out, target_a3m=tgt, binder_a3m=None)
    return os.path.join(out, "d1.a3m")


def test_every_chain_has_an_unpaired_row() -> None:
    """THE regression: the binder must not end up with an empty unpaired MSA."""
    with tempfile.TemporaryDirectory() as tmp:
        lens, card, unpaired, paired, _ = _route(_write(tmp))
        assert lens == [len(TARGET), len(BINDER)], lens
        assert card == [1, 1], card
        assert unpaired[0] > 0, "target chain has no unpaired MSA rows"
        assert unpaired[1] > 0, (
            "BINDER chain has 0 unpaired MSA rows -- AlphaFold will raise 'MSA 0 must contain "
            "at least one sequence', ColabFold will swallow it per query and STILL EXIT 0, and "
            "the step will report success having folded nothing")
        print(f"OK  unpaired depths per chain: target={unpaired[0]}, binder={unpaired[1]}")


def test_binder_is_single_sequence_depth_one() -> None:
    """The de novo binder gets exactly its own sequence -- no alignment, but not nothing."""
    with tempfile.TemporaryDirectory() as tmp:
        _, _, unpaired, _, rows = _route(_write(tmp))
        assert unpaired[1] == 1, f"binder unpaired depth {unpaired[1]}, expected exactly 1"
        row = [(h, s) for h, s, has in rows if has == [False, True]]
        assert len(row) == 1, f"expected 1 binder-only row, got {len(row)}"
        _, seq = row[0]
        assert seq == "-" * len(TARGET) + BINDER, (
            f"binder row is not its query padded over the target columns:\n  {seq}")
        print("OK  binder contributes exactly one row: its own sequence, left-padded")


def test_target_depth_is_preserved() -> None:
    """The target keeps its full alignment; that is the whole point of the target_msa step."""
    with tempfile.TemporaryDirectory() as tmp:
        _, _, unpaired, _, _ = _route(_write(tmp))
        assert unpaired[0] == 4, f"target unpaired depth {unpaired[0]}, expected 4 (query + 3)"
        print(f"OK  target alignment preserved at depth {unpaired[0]}")


def test_query_line_is_the_paired_row() -> None:
    """Sanity on the routing assumption this whole bug turned on."""
    with tempfile.TemporaryDirectory() as tmp:
        _, _, _, paired, rows = _route(_write(tmp))
        assert paired == 1, f"expected exactly 1 paired row (the query line), got {paired}"
        header, seq, has = rows[0]
        assert has == [True, True], "first row should carry residues in BOTH chains"
        assert seq == TARGET + BINDER, "first row should be the concatenated query"
        assert "\t" in header, f"query header should be tab-joined chain ids, got {header!r}"
        print("OK  query line routes to the PAIRED msa, not to either chain's unpaired msa")


if __name__ == "__main__":
    test_every_chain_has_an_unpaired_row()
    test_binder_is_single_sequence_depth_one()
    test_target_depth_is_preserved()
    test_query_line_is_the_paired_row()
    print("\ncomplex-a3m guards passed.")
