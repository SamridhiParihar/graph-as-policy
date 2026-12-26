"""ResumePolicy. base.py = interface; simple.py = next move / restart the step / ask the human;
vlm.py = a vision AI suggests, or goes on by itself."""
from intervention.resume.base import ResumePolicy
from intervention.resume.simple import AskHuman, NextMove, RestartStep
from intervention.resume.vlm import AskVlm

POLICIES = {p.name: p for p in (NextMove, RestartStep, AskHuman, AskVlm)}
DEFAULT_POLICY = AskHuman.name

__all__ = ["AskHuman", "AskVlm", "DEFAULT_POLICY", "NextMove", "POLICIES", "RestartStep", "ResumePolicy"]
