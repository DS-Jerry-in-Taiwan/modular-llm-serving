"""Config-level media validation run by the admission queue before queueing.

``validate_media_request`` is the single hook; engine-profile limits
(``unsupported_parameters``) and input asset checks (``asset_not_found``) are
added behind this same function.
"""
from __future__ import annotations

from typing import Any, Mapping

from inference_lab.media_contract import UNKNOWN_CONFIG, MediaGenerationRequest

from ..serving.admission import AdmissionRejected, MediaValidator


def validate_media_request(request: MediaGenerationRequest, profiles: Mapping[str, Any]) -> Any:
    """Return the engine profile for ``request`` or raise :class:`AdmissionRejected`.

    ``profiles`` maps ``config_id`` to the engine profile the supervisor
    receives in ``ensure(profile)``.
    """
    profile = profiles.get(request.config_id)
    if profile is None:
        raise AdmissionRejected(UNKNOWN_CONFIG, "config_id is not in the engine profile catalog")
    return profile


def media_validator(profiles: Mapping[str, Any]) -> MediaValidator:
    """Bind a profile catalog into the queue's ``media_validator`` hook."""
    catalog = dict(profiles)

    def validate(request: MediaGenerationRequest) -> Any:
        return validate_media_request(request, catalog)

    return validate
