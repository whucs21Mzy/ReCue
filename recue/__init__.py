__version__ = "0.1.0"


def __getattr__(name):
    if name == "ReCue":
        from .generate import ReCue

        return ReCue
    raise AttributeError(name)
