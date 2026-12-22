"""The signal that ends a harness step whose plan no longer fits."""


class StepOutdated(BaseException):
    """A human drove the robot, so this step must start again.

    Not an ``Exception`` on purpose: harness code that catches errors to try a
    fallback move must not catch this one."""
