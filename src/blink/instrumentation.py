"""Attach diagnostic ranges once, outside the benchmark loop."""


def bind_stage(profiler, name, operation):
    if profiler is None:
        return operation

    def traced(*args, **kwargs):
        with profiler.span(name):
            return operation(*args, **kwargs)

    return traced
