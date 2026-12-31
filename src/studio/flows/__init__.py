"""Flow registry. Import side-effects register every flow."""


def load_all() -> None:
    from . import h3, image, ltx, post, wan  # noqa: F401


load_all()
