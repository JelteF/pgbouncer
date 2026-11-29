import subprocess
import time

import pytest
from psycopg.rows import dict_row

from .utils import PG_MAJOR_VERSION, wait_until

pytestmark = pytest.mark.skipif(
    PG_MAJOR_VERSION < 20,
    reason="the GoAway protocol message is only supported by PostgreSQL 20+",
)

# What psql prints on stderr when it has received a GoAway message
GOAWAY_NOTICE = "Server requested graceful disconnect when convenient (GoAway)"


def server_pids(bouncer, dbname):
    servers = bouncer.admin("SHOW SERVERS", row_factory=dict_row)
    return [s["remote_pid"] for s in servers if s["database"] == dbname]


def wait_for_single_server(bouncer, dbname):
    for _ in wait_until(f"no server connection was opened for {dbname}"):
        pids = server_pids(bouncer, dbname)
        if len(pids) == 1:
            return pids[0]


def wait_for_server_close(bouncer, dbname, pid):
    for _ in wait_until(f"server connection {pid} was not closed"):
        if pid not in server_pids(bouncer, dbname):
            break


def start_psql(bouncer, **kwargs):
    """Starts a psql session that reads its commands from stdin

    psycopg has no way of telling that a GoAway was received, but psql reports
    it on stderr after the next query. libpq only requests GoAway messages when
    it is allowed to use protocol version 3.2 or higher, which it is not by
    default.
    """
    kwargs.setdefault("max_protocol_version", "latest")
    bouncer.set_default_connection_options(kwargs)
    conninfo = " ".join(f"{k}={v}" for k, v in kwargs.items())
    return subprocess.Popen(
        ["psql", "-X", "-q", conninfo],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def send_to_psql(psql, commands):
    psql.stdin.write(commands)
    psql.stdin.flush()


def finish_psql(psql, commands=""):
    stdout, stderr = psql.communicate(commands + "\\q\n", timeout=10)
    assert psql.returncode == 0, stderr
    return stdout, stderr


@pytest.fixture(autouse=True)
def request_goaway_from_servers(bouncer):
    """PgBouncer only asks servers for GoAway messages with protocol 3.2"""
    bouncer.admin("set server_max_protocol_version='3.2'")


def test_no_goaway_from_server_with_protocol_3_0(pg, bouncer):
    """Protocol extensions are not requested together with protocol 3.0"""
    bouncer.admin("set server_max_protocol_version='3.0'")
    bouncer.test(dbname="p3x")
    pid = wait_for_single_server(bouncer, "p3x")

    assert pg.sql_value("SELECT pg_goaway_backend(%s)", (pid,))
    time.sleep(0.5)
    assert pid in server_pids(bouncer, "p3x")


def test_goaway_from_server_idle(pg, bouncer):
    """An unused server connection is closed when the server sends GoAway"""
    bouncer.test(dbname="p3x")
    pid = wait_for_single_server(bouncer, "p3x")

    with bouncer.log_contains(r"server requested disconnect \(GoAway\)"):
        assert pg.sql_value("SELECT pg_goaway_backend(%s)", (pid,))
        wait_for_server_close(bouncer, "p3x", pid)

    # a new server connection is opened for the next query
    bouncer.test(dbname="p3x")


def test_goaway_from_server_in_transaction(pg, bouncer):
    """A server connection that is in use is closed once it is released"""
    with bouncer.conn(dbname="p3x", autocommit=False) as conn:
        cur = conn.cursor()
        pid = cur.execute("SELECT pg_backend_pid()").fetchone()[0]

        assert pg.sql_value("SELECT pg_goaway_backend(%s)", (pid,))
        # give PgBouncer some time to receive the message
        time.sleep(0.5)

        # the transaction is not disturbed
        assert cur.execute("SELECT pg_backend_pid()").fetchone()[0] == pid
        assert pid in server_pids(bouncer, "p3x")
        conn.commit()

        wait_for_server_close(bouncer, "p3x", pid)

        # the client did not notice anything, and gets a new server
        new_pid = cur.execute("SELECT pg_backend_pid()").fetchone()[0]
        assert new_pid != pid
        conn.commit()


def test_goaway_from_server_session_pooling(pg, bouncer):
    """With session pooling only the client can release the server

    So the GoAway of the server is passed on to a client that asked for such
    messages.
    """
    psql = start_psql(bouncer, dbname="p3")
    send_to_psql(psql, "SELECT 'before';\n")
    pid = wait_for_single_server(bouncer, "p3")

    assert pg.sql_value("SELECT pg_goaway_backend(%s)", (pid,))
    time.sleep(0.5)

    stdout, stderr = finish_psql(psql, "SELECT 'after';\n")
    assert "after" in stdout
    assert GOAWAY_NOTICE in stderr

    wait_for_server_close(bouncer, "p3", pid)


def test_goaway_from_server_not_forwarded(pg, bouncer):
    """With transaction pooling the GoAway of a server is not for the client"""
    psql = start_psql(bouncer, dbname="p3x")
    send_to_psql(psql, "BEGIN;\n")
    pid = wait_for_single_server(bouncer, "p3x")

    assert pg.sql_value("SELECT pg_goaway_backend(%s)", (pid,))
    time.sleep(0.5)

    stdout, stderr = finish_psql(psql, "SELECT 'after';\nCOMMIT;\n")
    assert "after" in stdout
    assert GOAWAY_NOTICE not in stderr


def test_goaway_on_shutdown_idle_client(bouncer):
    """An idle client is asked to disconnect when PgBouncer waits for that"""
    psql = start_psql(bouncer, dbname="p3x")
    send_to_psql(psql, "SELECT 'before';\n")
    wait_for_single_server(bouncer, "p3x")

    bouncer.admin("SHUTDOWN WAIT_FOR_CLIENTS")
    # idle clients are handled by the janitor, so give it time to run
    time.sleep(1)

    stdout, stderr = finish_psql(psql, "SELECT 'after';\n")
    assert "after" in stdout
    assert GOAWAY_NOTICE in stderr


def test_goaway_on_shutdown_active_client(bouncer):
    """A client that is running a query gets GoAway before ReadyForQuery"""
    psql = start_psql(bouncer, dbname="p3x")
    send_to_psql(psql, "SELECT pg_sleep(2);\n")
    for _ in wait_until("query did not reach a server"):
        servers = bouncer.admin("SHOW SERVERS", row_factory=dict_row)
        if any(server["state"] == "active" for server in servers):
            break

    bouncer.admin("SHUTDOWN WAIT_FOR_CLIENTS")

    # psql reports the GoAway right after the query during which it arrived
    _, stderr = finish_psql(psql)
    assert GOAWAY_NOTICE in stderr


def test_no_goaway_on_shutdown_without_extension(bouncer):
    """A client that did not ask for GoAway messages does not get them"""
    psql = start_psql(bouncer, dbname="p3x", max_protocol_version="3.0")
    send_to_psql(psql, "SELECT 'before';\n")
    wait_for_single_server(bouncer, "p3x")

    bouncer.admin("SHUTDOWN WAIT_FOR_CLIENTS")
    time.sleep(1)

    stdout, stderr = finish_psql(psql, "SELECT 'after';\n")
    assert "after" in stdout
    assert GOAWAY_NOTICE not in stderr
