import hashlib
from arbiter import agent, systems, posthoc

def test_guidance_extends_prompt_without_touching_frozen_text():
    before = hashlib.sha256(agent.SYSTEM_PROMPT.encode()).hexdigest()
    posthoc.apply_guidance()
    assert systems.SYSTEM_PROMPT.startswith(agent.SYSTEM_PROMPT) and "donors as the units" in systems.SYSTEM_PROMPT
    assert hashlib.sha256(agent.SYSTEM_PROMPT.encode()).hexdigest() == before
    assert "donors as the units" not in agent.SYSTEM_PROMPT
