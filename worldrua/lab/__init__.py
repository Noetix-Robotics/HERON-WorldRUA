"""The lab: the tooling that runs WorldRUA's official RoboDojo episodes at scale (DESIGN section 1).

* :mod:`worldrua.lab.cells`     cells, task sets, the held-out and Open-task guards;
* :mod:`worldrua.lab.install`   freeze a commit, build an evaluation root for it;
* :mod:`worldrua.lab.episode`   one official episode of one cell, its ``outcome.json``;
* :mod:`worldrua.lab.dispatch`  many cells over GPUs and codex homes;
* :mod:`worldrua.lab.report`    the board formula and paired tests;
* :mod:`worldrua.lab.book`      the cell book (opaque run folders);
* ``stub_policy/``: a stand-in for the policy shell.
"""
