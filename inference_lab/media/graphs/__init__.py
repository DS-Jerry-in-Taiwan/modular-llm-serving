"""Named ComfyUI graph templates, owned by the ComfyUI engine adapter.

A template turns validated request parameters plus the profile's model file
names into a ComfyUI API-format node graph.  Model or node changes are fixed
here, in one place, never in application code.  Each template declares the
model roles it needs, the media kinds it serves and the node whose output is
the result video.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .h3 import H3_EXTEND, H3_T2V
from .ltx25 import LTX25_FLF


@dataclass(frozen=True)
class GraphParams:
    """Everything a template may read from a request, already validated.

    Input images and the guide clip are names of files already uploaded into
    ComfyUI's input folder, never asset IDs or host paths.
    """

    prompt: str
    width: int
    height: int
    frames: int
    seed: int
    steps: int
    fps: int
    with_audio: bool
    filename_prefix: str
    first_image: str | None = None
    last_image: str | None = None
    guide_video: str | None = None
    guide_at_frame: int = 0
    #: Frames taken from the end of the guide clip (profile default); ``None`` uses the whole clip.
    guide_frames: int | None = None
    #: Negative conditioning text from the profile defaults (templates that take one); ``None`` = empty.
    negative_prompt: str | None = None


@dataclass(frozen=True)
class GraphTemplate:
    name: str
    kinds: frozenset[str]
    required_roles: frozenset[str]
    optional_roles: frozenset[str]
    output_node: str
    build: Callable[[Mapping[str, str], GraphParams], dict[str, Any]]

    def check_roles(self, roles: set[str] | frozenset[str]) -> None:
        """Raise ``ValueError`` unless ``roles`` covers the required and only known roles."""
        missing = self.required_roles - set(roles)
        if missing:
            raise ValueError(f"graph template {self.name} needs model roles {', '.join(sorted(missing))}")
        unknown = set(roles) - self.required_roles - self.optional_roles
        if unknown:
            raise ValueError(f"graph template {self.name} does not use model roles {', '.join(sorted(unknown))}")


TEMPLATES: dict[str, GraphTemplate] = {
    template.name: template for template in (GraphTemplate(**spec) for spec in (H3_T2V, H3_EXTEND, LTX25_FLF))
}


def get_template(name: str) -> GraphTemplate:
    try:
        return TEMPLATES[name]
    except KeyError:
        raise KeyError(f"unknown graph template {name!r}") from None


def build_graph(name: str, models: Mapping[str, str], params: GraphParams) -> dict[str, Any]:
    """Build the API-format graph for template ``name``.

    ``models`` maps a model role to the file name ComfyUI knows it by.
    Raises ``KeyError`` for an unknown template, ``ValueError`` for bad roles.
    """
    template = get_template(name)
    template.check_roles(set(models))
    return template.build(models, params)


__all__ = ["GraphParams", "GraphTemplate", "TEMPLATES", "build_graph", "get_template"]
