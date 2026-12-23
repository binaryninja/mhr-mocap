"""mhr-mocap: World-grounded differentiable 3D human body, foot, and hand motion capture on Meta MHR."""

__version__ = "1.3.0"


def __getattr__(name: str):
    if name in ("Options", "run_video"):
        from mhr_mocap import pipeline

        return getattr(pipeline, name)
    if name == "Assets":
        from mhr_mocap import assets

        return getattr(assets, name)
    raise AttributeError(f"module 'mhr_mocap' has no attribute {name!r}")


__all__ = ["Assets", "Options", "run_video", "__version__"]
