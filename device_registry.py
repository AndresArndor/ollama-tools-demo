"""Persistent camera and watch settings, and bounded camera event history."""
import json
import os
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

MAX_CAMERA_EVENTS = 100


def registry_path():
    bot = Path(os.getenv('OLLAMA_TELEGRAM_DB', Path(__file__).parent / '.telegram/bot.sqlite3'))
    return Path(os.getenv('OLLAMA_DEVICE_DB', bot.with_name('devices.sqlite3')))


class DeviceSettingsChanged(RuntimeError):
    pass


class DeviceRegistry:
    def __init__(self, path=None):
        self.path = Path(path) if path else registry_path()

    @contextmanager
    def database(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(fd)
        db = sqlite3.connect(self.path, timeout=8)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.executescript('''CREATE TABLE IF NOT EXISTS devices (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, settings TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT);
                    CREATE TABLE IF NOT EXISTS camera_events (
                    id INTEGER PRIMARY KEY, camera TEXT NOT NULL, created REAL NOT NULL,
                    result TEXT NOT NULL, image BLOB, video BLOB);''')
                db.execute('BEGIN IMMEDIATE')
                columns = {column['name'] for column in db.execute('PRAGMA table_info(camera_events)')}
                if 'video' not in columns:
                    db.execute('ALTER TABLE camera_events ADD COLUMN video BLOB')
                if 'motion_samples' not in columns:
                    db.execute('ALTER TABLE camera_events ADD COLUMN motion_samples BLOB')
                # Deleted event IDs must never be reused by a later photograph.
                db.execute("INSERT OR IGNORE INTO metadata(key,value) "
                           "SELECT 'camera_event_sequence', COALESCE(MAX(id),0) FROM camera_events")
                if not db.execute("SELECT 1 FROM metadata WHERE key='watch_migrated'").fetchone():
                    address = os.getenv('OLLAMA_BIP_ADDRESS', '').upper()
                    key = os.getenv('OLLAMA_BIP_KEY_FILE', '')
                    if re.fullmatch(r'(?:[0-9A-F]{2}:){5}[0-9A-F]{2}', address) and key:
                        settings = dict(name='Amazfit Bip', type='bip', address=address,
                                        key_path=key, default=True, completion_alerts=True)
                        db.execute('INSERT INTO devices VALUES (?, ?, ?)',
                                   (uuid.uuid4().hex, 'watch', json.dumps(settings)))
                        db.execute("INSERT INTO metadata VALUES ('watch_migrated', '1')")
                yield db
        finally:
            db.close()

    @staticmethod
    def decode(row):
        return {'id': row['id'], **json.loads(row['settings'])}

    def list(self, kind):
        with self.database() as db:
            return [self.decode(row) for row in db.execute('SELECT * FROM devices WHERE kind=? ORDER BY rowid', (kind,))]

    def get(self, kind, identifier):
        with self.database() as db:
            row = db.execute('SELECT * FROM devices WHERE kind=? AND id=?', (kind, identifier)).fetchone()
            return self.decode(row) if row else None

    def save(self, kind, settings, identifier=None, *, expected=None):
        with self.database() as db:
            if identifier:
                row = db.execute('SELECT * FROM devices WHERE kind=? AND id=?', (kind, identifier)).fetchone()
                if not row:
                    raise KeyError(identifier)
                if expected is not None and self.decode(row) != expected:
                    raise DeviceSettingsChanged('Device settings changed. Refresh and try again.')
            if kind == 'watch':
                db.execute("INSERT OR IGNORE INTO metadata VALUES ('watch_migrated', '1')")
            if kind == 'watch' and settings.get('default'):
                for row in db.execute("SELECT * FROM devices WHERE kind='watch'").fetchall():
                    previous = json.loads(row['settings'])
                    previous['default'] = False
                    db.execute('UPDATE devices SET settings=? WHERE id=?', (json.dumps(previous), row['id']))
            identifier = identifier or uuid.uuid4().hex
            db.execute('INSERT INTO devices VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET settings=excluded.settings',
                       (identifier, kind, json.dumps(settings)))
        return {'id': identifier, **settings}

    def delete(self, kind, identifier):
        with self.database() as db:
            removed = db.execute('DELETE FROM devices WHERE kind=? AND id=?', (kind, identifier)).rowcount
            if removed and kind == 'camera':
                db.execute('DELETE FROM camera_events WHERE camera=?', (identifier,))
            return bool(removed)

    def add_event(self, camera, result, image=None, *, video=None, motion_samples=None):
        with self.database() as db:
            if not db.execute("SELECT 1 FROM devices WHERE kind='camera' AND id=?", (camera,)).fetchone():
                return None
            db.execute("UPDATE metadata SET value=CAST(value AS INTEGER)+1 WHERE key='camera_event_sequence'")
            identifier = int(db.execute("SELECT value FROM metadata WHERE key='camera_event_sequence'").fetchone()[0])
            db.execute('INSERT INTO camera_events(id,camera,created,result,image,video,motion_samples) VALUES (?,?,?,?,?,?,?)',
                       (identifier, camera, time.time(), json.dumps(result), image, video, motion_samples))
            db.execute('DELETE FROM camera_events WHERE camera=? AND id NOT IN '
                       '(SELECT id FROM camera_events WHERE camera=? ORDER BY id DESC LIMIT ?)',
                       (camera, camera, MAX_CAMERA_EVENTS))
            return identifier

    def delete_events(self, camera, ids=None):
        """Delete saved events and their images for one camera in a single transaction."""
        with self.database() as db:
            if not db.execute("SELECT 1 FROM devices WHERE kind='camera' AND id=?", (camera,)).fetchone():
                raise KeyError(camera)
            condition, params = 'camera=?', [camera]
            if ids is not None:
                if not ids:
                    return []
                condition += ' AND id IN (' + ','.join('?' for _ in ids) + ')'
                params.extend(ids)
            deleted = [row['id'] for row in db.execute('SELECT id FROM camera_events WHERE ' + condition, params)]
            db.execute('DELETE FROM camera_events WHERE ' + condition, params)
            return deleted

    def events(self, camera):
        with self.database() as db:
            rows = db.execute('SELECT id,created,result,image IS NOT NULL AS has_image,video IS NOT NULL AS has_video,'
                              'motion_samples IS NOT NULL AS has_motion_samples FROM camera_events '
                              'WHERE camera=? ORDER BY id DESC', (camera,)).fetchall()
            return [dict(id=row['id'], created=row['created'], has_image=bool(row['has_image']), has_video=bool(row['has_video']),
                         has_motion_samples=bool(row['has_motion_samples']),
                         **json.loads(row['result'])) for row in rows]

    def event_image(self, camera, event):
        with self.database() as db:
            row = db.execute('SELECT image FROM camera_events WHERE camera=? AND id=?', (camera, event)).fetchone()
            return row['image'] if row else None

    def event_video(self, camera, event):
        with self.database() as db:
            row = db.execute('SELECT video FROM camera_events WHERE camera=? AND id=?', (camera, event)).fetchone()
            return row['video'] if row else None

    def event_motion_samples(self, camera, event):
        with self.database() as db:
            row = db.execute('SELECT motion_samples FROM camera_events WHERE camera=? AND id=?',
                             (camera, event)).fetchone()
            if not row or row['motion_samples'] is None:
                return None
            return json.loads(row['motion_samples'])
