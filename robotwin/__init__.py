"""WorldRUA on RoboTwin 2.0 (two ARX X5 arms): body, brief, task guard, policy shell, environment driver, runner.

Policy side (what the agent's process and the controller use): ``body.py`` (the platform's constants), ``brief.py``
(the task brief: the instruction only), ``policy/`` (the XPolicyLab policy shell). Environment side (RoboTwin's own
code, its expert and its success check; never reached by the agent): ``env/driver.py``. ``lab.py`` runs one episode
of the two; ``tasks.py`` holds the pre-registered withheld tasks and refuses them outside an evaluation.
"""
