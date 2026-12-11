"""Stub: nuPlan's lidar loader imports pytest, inference never uses it."""


def fail(msg="", pytrace=True):
    raise AssertionError(msg)


def __getattr__(name):
    raise AttributeError(f"pytest.{name} is not installed in this image")
