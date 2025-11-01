from dataclasses import dataclass


@dataclass
class PolicyConfig:
    require_reviewer_for_clinical_flags: bool = True
    blocked_countries: tuple[str, ...] = ("IR", "KP", "SY", "CU", "RU")
    min_threshold_for_auto_release: float = 0.50
    # NEW: optional post-verify gate (0..1). If None, don’t gate on TruthNet.
    truthnet_min_score: float | None = 0.70


class PolicyError(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail


def enforce_policies(
    *, domain: str, thr: float, headers: dict[str, str], cfg: PolicyConfig
) -> None:
    phi = headers.get("x-phi-scrubbed", "false").lower() in ("true", "1", "yes")
    if domain == "medical" and not phi:
        raise PolicyError("phi_scrub_required", "PHI scrub not confirmed by upstream filter")

    country = (headers.get("x-geo-country") or "").upper()
    if country in cfg.blocked_countries:
        raise PolicyError("export_blocked", f"Export restricted for country={country}")

    if (
        domain == "medical"
        and cfg.require_reviewer_for_clinical_flags
        and thr < cfg.min_threshold_for_auto_release
    ):
        reviewer = headers.get("x-reviewer-approved", "")
        if reviewer.strip().lower() not in ("true", "1", "yes"):
            raise PolicyError("review_required", "Reviewer sign-off required at this threshold")
