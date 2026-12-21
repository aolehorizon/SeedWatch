"""Domain exceptions for the Vision module."""


class VisionError(Exception):
    """Base class for errors raised by Vision."""


class InvalidConfigError(VisionError, ValueError):
    """Raised when the Vision configuration is internally inconsistent."""


class ImageLoadError(VisionError, ValueError):
    """Raised when an image cannot be loaded or is unsuitable for analysis."""


class RegistrationError(VisionError):
    """Raised when camera registration cannot be completed."""


class GridLocalizationError(VisionError):
    """Raised when the 3x3 layout cannot be localized."""
