"""Compatibility facade for the write-off restatement / credit replay subsystem.

The canonical implementation lives in :mod:`sme_credit_calibrator.replay`;
this module re-exports its public surface under the restatement-domain names
used by the service layer and CLI workflows.
"""

from __future__ import annotations

from sme_credit_calibrator.replay import (
    ArbitrationDecision,
    BatchApplyResult,
    BatchInterruptedError,
    BatchStatus,
    CorrectionEvent,
    CorrectionItem,
    CorrectionErrorCode,
    CorrectionLedger,
    CreditReplayer,
    CurrentCalibrationBoard,
    DeliveryVerdict,
    LeaseStatus,
    PeriodCalibration,
    PeriodStatus,
    ReplayArbiter,
    ReplayBasis,
    ReplayLease,
    ReplayReport,
    RestatementService,
    measure_replay,
)
from sme_credit_calibrator.replay.fault import run_fault_replay

# Domain-friendly aliases.
RestatementManager = RestatementService
CorrectionBatchService = RestatementService
CreditReplayEngine = CreditReplayer
RestatementReplayer = CreditReplayer
ReplayEngine = CreditReplayer
CorrectionBoard = CurrentCalibrationBoard
ReplayArbitrator = ReplayArbiter

__all__ = [
    "RestatementService",
    "RestatementManager",
    "CorrectionBatchService",
    "CreditReplayer",
    "CreditReplayEngine",
    "RestatementReplayer",
    "ReplayEngine",
    "CorrectionLedger",
    "CurrentCalibrationBoard",
    "CorrectionBoard",
    "ReplayArbiter",
    "ReplayArbitrator",
    "ArbitrationDecision",
    "BatchApplyResult",
    "BatchInterruptedError",
    "BatchStatus",
    "CorrectionEvent",
    "CorrectionItem",
    "CorrectionErrorCode",
    "DeliveryVerdict",
    "LeaseStatus",
    "PeriodCalibration",
    "PeriodStatus",
    "ReplayBasis",
    "ReplayLease",
    "ReplayReport",
    "measure_replay",
    "run_fault_replay",
]
