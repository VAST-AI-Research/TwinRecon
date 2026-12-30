"""Public TwinRecon inference API; heavy models are imported only when requested."""
from .config import InferenceConfig
from .io import prepare_rgba_image

__all__ = ['TwinReconPipeline', 'InferenceConfig', 'ReconstructionResult', 'prepare_rgba_image',
           'refine_with_pixal3d']


def __getattr__(name):
    if name == 'refine_with_pixal3d':
        from .refinement import refine_with_pixal3d
        return refine_with_pixal3d
    if name == 'TwinReconPipeline':
        from .pipeline import TwinReconPipeline
        return TwinReconPipeline
    if name == 'ReconstructionResult':
        from .result import ReconstructionResult
        return ReconstructionResult
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
