"""The daemon's memory: jobs, a few settings, and guard events, in SQLite.

The database holds each submitter's environment (which can contain API keys), so the file is
private to the user. Only the daemon opens it.
"""

import json
import os
import sqlite3
from collections.abc import Callable, Iterable
from pathlib import Path

from dibs.model import TERMINAL, Job, State, job_from_dict, job_to_dict, script_name, script_of

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, state TEXT NOT NULL, data TEXT NOT NULL, ended REAL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, time REAL NOT NULL, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs (state);
"""
_TERMINAL = tuple(str(s) for s in TERMINAL)
# A job canceled while it waited never ran: it shows nothing of what its command needs, and counted among
# the newest finished jobs, a batch cancel would push out the runs that do (#380).
_RAN = "(state != ? OR json_extract(data, '$.started') IS NOT NULL)"
_CANCELLED = str(State.CANCELLED)


def _script(cwd: str, argv: list[str]) -> str | None:
    """What makes two jobs runs of the same script: the folder and the script (see model.script_of)."""
    script = script_of(argv)
    return json.dumps([cwd, script]) if script else None


def _command(cwd: str, argv: list[str]) -> str:
    """What makes two jobs the same command: the folder and the exact command line."""
    return json.dumps([cwd, list(argv)])


class Store:
    def __init__(self, path: Path):
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        os.chmod(path, 0o600)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        with self._db:
            self._db.executescript(_SCHEMA)
            self._add_ended_column()
            self._add_command_column()
            self._add_script_column()
            self._add_script_name_column()

    def _add_ended_column(self) -> None:
        """Databases from before the ended column get it, filled in from each job's data."""
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(jobs)")}
        if "ended" not in columns:
            self._db.execute("ALTER TABLE jobs ADD COLUMN ended REAL")
            rows = self._db.execute("SELECT id, data FROM jobs").fetchall()
            self._db.executemany(
                "UPDATE jobs SET ended = ? WHERE id = ?", [(json.loads(data).get("ended"), i) for i, data in rows]
            )
        self._db.execute("CREATE INDEX IF NOT EXISTS jobs_ended ON jobs (ended)")

    def _add_command_column(self) -> None:
        """Databases from before the command column get it, filled in from each job's data."""
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(jobs)")}
        if "command" not in columns:
            self._db.execute("ALTER TABLE jobs ADD COLUMN command TEXT")
            rows = self._db.execute("SELECT id, data FROM jobs").fetchall()
            commands = []
            for i, data in rows:
                d = json.loads(data) if data else {}
                commands.append((_command(d.get("cwd", ""), d.get("argv", [])), i))
            self._db.executemany("UPDATE jobs SET command = ? WHERE id = ?", commands)
        self._db.execute("CREATE INDEX IF NOT EXISTS jobs_command ON jobs (command)")

    def _add_script_column(self) -> None:
        """Databases from before the script column get it, filled in from each job's data."""
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(jobs)")}
        if "script" not in columns:
            self._db.execute("ALTER TABLE jobs ADD COLUMN script TEXT")
            rows = self._db.execute("SELECT id, data FROM jobs").fetchall()
            scripts = []
            for i, data in rows:
                d = json.loads(data) if data else {}
                scripts.append((_script(d.get("cwd", ""), d.get("argv", [])), i))
            self._db.executemany("UPDATE jobs SET script = ? WHERE id = ?", scripts)
        self._db.execute("CREATE INDEX IF NOT EXISTS jobs_script ON jobs (script)")

    def _add_script_name_column(self) -> None:
        """Databases from before the script_name column get it, filled in from each job's data."""
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(jobs)")}
        if "script_name" not in columns:
            self._db.execute("ALTER TABLE jobs ADD COLUMN script_name TEXT")
            rows = self._db.execute("SELECT id, data FROM jobs").fetchall()
            names = []
            for i, data in rows:
                d = json.loads(data) if data else {}
                names.append((script_name(d.get("argv", [])), i))
            self._db.executemany("UPDATE jobs SET script_name = ? WHERE id = ?", names)
        self._db.execute("CREATE INDEX IF NOT EXISTS jobs_script_name ON jobs (script_name)")

    def close(self) -> None:
        self._db.close()

    def add_job(self, job: Job) -> int:
        with self._db:
            cur = self._db.execute("INSERT INTO jobs (state, data) VALUES (?, '')", (str(job.state),))
            job.id = cur.lastrowid
            self._db.execute(
                "UPDATE jobs SET data = ?, ended = ?, command = ?, script = ?, script_name = ? WHERE id = ?",
                (json.dumps(job_to_dict(job, include_env=True)), job.ended, _command(job.cwd, job.argv),
                 _script(job.cwd, job.argv), script_name(job.argv), job.id),  # fmt: skip
            )
        return job.id

    def update_job(self, job: Job) -> None:
        self.update_jobs([job])

    def update_jobs(self, jobs: Iterable[Job]) -> None:
        """Save these jobs in one transaction: each commit waits for the disk (#318)."""
        rows = [(str(job.state), json.dumps(job_to_dict(job, include_env=True)), job.ended,
                 _command(job.cwd, job.argv), _script(job.cwd, job.argv), script_name(job.argv), job.id) for job in jobs]  # fmt: skip
        if not rows:
            return
        with self._db:
            self._db.executemany(
                "UPDATE jobs SET state = ?, data = ?, ended = ?, command = ?, script = ?, script_name = ? WHERE id = ?",
                rows,
            )

    def _newest(self, where: str, args: tuple, limit: int, keep: Callable[[Job], object] | None) -> list[Job]:
        """The newest `limit` finished jobs matching `where` that `keep` accepts, newest first. It reads back until
        it has that many or none are left: cut to `limit` first, a burst of runs `keep` refuses would hide the
        ones before it (#406)."""
        marks = ",".join("?" * len(_TERMINAL))
        rows = self._db.execute(
            f"SELECT data FROM jobs WHERE {where} AND state IN ({marks}) AND {_RAN} ORDER BY ended DESC, id DESC",
            (*args, *_TERMINAL, _CANCELLED),
        )
        runs: list[Job] = []
        for (data,) in rows:
            job = job_from_dict(json.loads(data))
            if keep is None or keep(job):
                runs.append(job)
                if len(runs) == limit:
                    break
        rows.close()
        return runs

    def earlier_runs(self, cwd: str, argv: list[str], limit: int = 3, keep=None) -> list[Job]:
        """Finished runs of this command in this folder, newest first; with `keep`, only those it accepts."""
        return self._newest("command = ?", (_command(cwd, argv),), limit, keep)

    def earlier_runs_of_script(self, cwd: str, script: str, limit: int = 3, keep=None) -> list[Job]:
        """Finished runs of this script in this folder, with any arguments, newest first."""
        return self._newest("script = ?", (json.dumps([cwd, script]),), limit, keep)

    def earlier_runs_in_session(self, session: str, name: str, since: float, limit: int = 3, keep=None) -> list[Job]:
        """Finished runs of a script of this file name (see _script_name) by this session, in any folder,
        that ended at or after `since`, newest first (#229)."""
        where = "script_name = ? AND ended >= ? AND json_extract(data, '$.session') = ?"
        return self._newest(where, (name, since, session), limit, keep)

    def tried_less(self, cwd: str, argv: list[str], session: str, mem: int, since: float, within: float) -> bool:
        """Whether a run of this command here, of its script here with any arguments, or of a script of the same
        file name by this session in any folder, asked for less than `mem` of RAM and failed on its own (dibs
        recorded no reason) within `within` seconds of starting, and ended at or after `since` (#420). One query,
        whatever the number of runs (#351)."""
        row = self._db.execute(
            "SELECT 1 FROM jobs WHERE (command = ? OR script = ? OR (script_name = ? AND json_extract(data, '$.session') = ?)) "
            "AND state = ? AND ended >= ? AND ended - json_extract(data, '$.started') < ? "
            "AND json_extract(data, '$.request.mem') < ? AND coalesce(json_extract(data, '$.reason'), '') = '' LIMIT 1",
            (_command(cwd, argv), _script(cwd, argv), script_name(argv), session, str(State.FAILED), since, within, mem),
        ).fetchone()
        return row is not None

    def get_job(self, job_id: int) -> Job | None:
        row = self._db.execute("SELECT data FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return job_from_dict(json.loads(row[0])) if row else None

    def jobs(self, states: Iterable[State] | None = None) -> list[Job]:
        if states is None:
            rows = self._db.execute("SELECT data FROM jobs ORDER BY id").fetchall()
        else:
            wanted = [str(s) for s in states]
            marks = ",".join("?" * len(wanted))
            rows = self._db.execute(
                f"SELECT data FROM jobs WHERE state IN ({marks}) ORDER BY id", wanted
            ).fetchall()
        return [job_from_dict(json.loads(r[0])) for r in rows]

    def _finished(self, condition: str, t: float) -> list[Job]:
        marks = ",".join("?" * len(_TERMINAL))
        rows = self._db.execute(
            f"SELECT data FROM jobs WHERE state IN ({marks}) AND ended {condition} ? ORDER BY id",
            (*_TERMINAL, t),
        ).fetchall()
        return [job_from_dict(json.loads(r[0])) for r in rows]

    def finished_before(self, t: float) -> list[Job]:
        """Finished jobs that ended before t (found by the ended column, not by decoding every job)."""
        return self._finished("<", t)

    def ran_again(self, job: Job, session: str, since: float) -> bool:
        """Whether the session submitted the same command in the same folder again at or after since, in
        any state: found by the command index, not by decoding every job since (#320)."""
        return self._db.execute(
            "SELECT 1 FROM jobs WHERE command = ? AND id != ? AND json_extract(data, '$.session') = ? "
            "AND json_extract(data, '$.submitted') >= ? LIMIT 1",
            (_command(job.cwd, job.argv), job.id, session, since),
        ).fetchone() is not None

    def run_times(self, session: str, since: float) -> list[tuple]:
        """(state, started, ended, time asleep, estimate) of the session's jobs that ended at or after since,
        read without decoding each job (#320)."""
        marks = ",".join("?" * len(_TERMINAL))
        return self._db.execute(
            "SELECT state, json_extract(data, '$.started'), ended, json_extract(data, '$.asleep'), "
            "json_extract(data, '$.request.time') FROM jobs "
            f"WHERE state IN ({marks}) AND ended >= ? AND json_extract(data, '$.session') = ?",
            (*_TERMINAL, since, session),
        ).fetchall()

    def finished_since(self, t: float) -> list[Job]:
        """Finished jobs that ended at or after t."""
        return self._finished(">=", t)

    def delete_jobs(self, ids: Iterable[int]) -> None:
        with self._db:
            self._db.executemany("DELETE FROM jobs WHERE id = ?", [(i,) for i in ids])

    def get_meta(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def meta_items(self, prefix: str) -> list[tuple[str, str]]:
        return self._db.execute("SELECT key, value FROM meta WHERE key LIKE ? || '%'", (prefix,)).fetchall()

    def delete_meta(self, keys: Iterable[str]) -> None:
        with self._db:
            self._db.executemany("DELETE FROM meta WHERE key = ?", [(k,) for k in keys])

    def set_meta(self, key: str, value: str) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def add_event(self, kind: str, data: dict, time: float) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO events (kind, time, data) VALUES (?, ?, ?)", (kind, time, json.dumps(data))
            )

    def events(self, since: float) -> list[dict]:
        rows = self._db.execute(
            "SELECT id, kind, time, data FROM events WHERE time >= ? ORDER BY id", (since,)
        ).fetchall()
        return [{"kind": kind, "time": time, **json.loads(data), "event_id": i} for i, kind, time, data in rows]

    def delete_events_before(self, t: float) -> None:
        with self._db:
            self._db.execute("DELETE FROM events WHERE time < ?", (t,))
