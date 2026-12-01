"""Executable prototype of the paper's privatiser release path.

The default protected-sum backend implements the vector-mask first attempt described
by OPA: masked updates go to the server while encrypted Shamir shares of their
vector masks go to the committee. The opt-in LWR reference backend replaces
vector-mask sharing with short-seed sharing and a rounding codec, using the
same ledger and certification layer. That path also includes an independent
hash mask. Accepted-input proofs are not implemented; this is not a complete
active OPA backend and its parameters have no audited security level.
"""

from .protocol import (
    MODE_FULL,
    MODE_HIDDEN,
    MODE_PROTECTED_SUM,
    OpeningResponse,
    OpeningWitness,
    PrivatiserCommittee,
    ReleaseAborted,
    ReleaseDeliveryPending,
    RoundMetrics,
    RoundResult,
    opening_threshold,
    verify_opening_witness,
)
from .client_upload import ClientRoster, ClientSigner, ClientUpload, client_upload_digest
from .opalwr import LWRCodec, LWRMaskGenerator
from .opalwr_backend import LWRBackend, LWRClientSetup, LWRClientUpload, LWRCollection
from .latency import (
    BaselineRound,
    DeadlineOutcome,
    LatencyScenario,
    evaluate_deadline,
    sample_attempt,
)

__all__ = [
    "MODE_FULL",
    "MODE_HIDDEN",
    "MODE_PROTECTED_SUM",
    "OpeningResponse",
    "OpeningWitness",
    "PrivatiserCommittee",
    "ReleaseAborted",
    "ReleaseDeliveryPending",
    "RoundMetrics",
    "RoundResult",
    "opening_threshold",
    "verify_opening_witness",
    "ClientRoster",
    "ClientSigner",
    "ClientUpload",
    "client_upload_digest",
    "LWRBackend",
    "LWRCodec",
    "LWRMaskGenerator",
    "LWRClientSetup",
    "LWRClientUpload",
    "LWRCollection",
    "BaselineRound",
    "DeadlineOutcome",
    "LatencyScenario",
    "evaluate_deadline",
    "sample_attempt",
]
