"""Credit replay, sealed-period backtests and correction arbitration.

Public entry points:

* :class:`RestatementService` - durable idempotent correction batches plus
  arbitrated per-period OOF replay;
* :class:`CreditReplayer` - streaming per-period calibration recomputation;
* :class:`CorrectionLedger` - SQLite WAL system-of-record for batches, events,
  application facts and sealed periods;
* :class:`CurrentCalibrationBoard` - revision-aware cohort/industry rates;
* :class:`ReplayArbiter` - in-flight result delivery arbitration;
* contracts (:class:`CorrectionItem`, :class:`BatchApplyResult`,
  :class:`ReplayReport`, :class:`PeriodCalibration`, ...).
"""

from sme_credit_calibrator.replay.arbiter import ReplayArbiter
from sme_credit_calibrator.replay.board import CurrentCalibrationBoard
from sme_credit_calibrator.replay.contracts import (
    ArbitrationDecision,
    BatchApplyResult,
    BatchInterruptedError,
    BatchStatus,
    CorrectionEvent,
    CorrectionItem,
    CorrectionErrorCode,
    DeliveryVerdict,
    LeaseStatus,
    PeriodCalibration,
    PeriodStatus,
    ReplayBasis,
    ReplayLease,
    ReplayReport,
)
from sme_credit_calibrator.replay.ledger import CorrectionLedger
from sme_credit_calibrator.replay.replayer import CreditReplayer, measure_replay
from sme_credit_calibrator.replay.service import RestatementService

__all__ = [
    "RestatementService",
    "CreditReplayer",
    "CorrectionLedger",
    "CurrentCalibrationBoard",
    "ReplayArbiter",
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
]
