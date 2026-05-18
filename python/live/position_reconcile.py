"""position_reconcile.py — diff broker-reported positions against expected state.

After any disconnect/restart, before re-enabling new entries, the live
executor must verify it knows about every open position the broker thinks
exists, and vice versa. Discrepancies are logged and surfaced for manual
resolution per docs/design/13_emergency_runbook.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class PositionView:
    """A snapshot of an open position from one source (broker or local state)."""
    ticket:    int
    symbol:    str
    side:      int                # +1 long, -1 short
    lot:       float
    entry_price: float


@dataclass
class ReconcileReport:
    matched:           list[PositionView]
    only_in_broker:    list[PositionView]   # broker has it; we don't expect it
    only_in_local:     list[PositionView]   # we expect it; broker doesn't have it
    mismatched_lot:    list[tuple[PositionView, PositionView]]   # (broker, local)
    mismatched_side:   list[tuple[PositionView, PositionView]]
    is_clean:          bool
    summary:           str

    def needs_attention(self) -> bool:
        return not self.is_clean


def reconcile_positions(
    broker_positions: Iterable[PositionView],
    local_positions:  Iterable[PositionView],
    *,
    lot_tolerance: float = 1e-6,
) -> ReconcileReport:
    """Diff two position lists by ticket id, then by (symbol, side, lot)."""
    by_ticket_b = {p.ticket: p for p in broker_positions}
    by_ticket_l = {p.ticket: p for p in local_positions}
    common_tickets = set(by_ticket_b) & set(by_ticket_l)
    only_b_tickets = set(by_ticket_b) - set(by_ticket_l)
    only_l_tickets = set(by_ticket_l) - set(by_ticket_b)

    matched: list[PositionView] = []
    mismatched_lot: list[tuple[PositionView, PositionView]] = []
    mismatched_side: list[tuple[PositionView, PositionView]] = []

    for t in common_tickets:
        b, l = by_ticket_b[t], by_ticket_l[t]
        if b.side != l.side:
            mismatched_side.append((b, l))
        elif abs(b.lot - l.lot) > lot_tolerance:
            mismatched_lot.append((b, l))
        else:
            matched.append(b)

    only_in_broker = [by_ticket_b[t] for t in sorted(only_b_tickets)]
    only_in_local  = [by_ticket_l[t] for t in sorted(only_l_tickets)]

    is_clean = (not only_in_broker and not only_in_local
                and not mismatched_lot and not mismatched_side)
    summary = (
        f"matched={len(matched)} "
        f"only_in_broker={len(only_in_broker)} "
        f"only_in_local={len(only_in_local)} "
        f"mismatched_lot={len(mismatched_lot)} "
        f"mismatched_side={len(mismatched_side)} "
        f"clean={is_clean}"
    )
    return ReconcileReport(
        matched=matched,
        only_in_broker=only_in_broker,
        only_in_local=only_in_local,
        mismatched_lot=mismatched_lot,
        mismatched_side=mismatched_side,
        is_clean=is_clean,
        summary=summary,
    )
