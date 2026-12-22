from pathlib import Path
from unittest.mock import MagicMock

import pytest

pytest.importorskip("docker")

from verl.utils.reward_score.coder1 import docker_exec  # noqa: E402


@pytest.mark.parametrize("code_len", [10, docker_exec.CLI_ARG_SIZE_LIMIT + 1])
def test_long_stdin_is_mounted_into_container(monkeypatch, code_len):
    stdin = "x" * (docker_exec.CLI_ARG_SIZE_LIMIT + 1)
    seen = {}

    def fake_run(**kwargs):
        (host_dir,) = kwargs["volumes"]
        seen["stdin"] = (Path(host_dir) / "stdin.txt").read_text()
        seen["bind"] = kwargs["volumes"][host_dir]["bind"]
        container = MagicMock()
        container.wait.return_value = {"StatusCode": 0}
        container.logs.return_value = b"ok"
        return container

    client = MagicMock()
    client.containers.run.side_effect = fake_run
    monkeypatch.setattr(docker_exec.docker, "from_env", lambda: client)

    assert docker_exec.code_exec_docker("#" * code_len, stdin=stdin, timeout=1) == (True, "ok")
    assert seen == {"stdin": stdin, "bind": "/tmp"}
