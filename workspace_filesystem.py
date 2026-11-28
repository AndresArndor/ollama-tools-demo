"""Confined text-file operations. This is not a sandbox for executing code.

All model paths are walked relative to directory descriptors without following
links. The workspace root is fixed by the application, never by a tool argument.
The lock serializes application writes, quotas, and version checks.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import difflib
import fcntl
import hashlib
from html.parser import HTMLParser
import itertools
import json
import os
from pathlib import Path
import re
import stat
import threading
import uuid

PROJECT_PARENT = Path(__file__).parent.resolve()
ROOT_NAME = 'coding_workspace'
WORKSPACE_READ_LIMIT = 4000
MAX_FILE_BYTES = 128 * 1024
MAX_TOTAL_BYTES = 16 * 1024 * 1024  # Includes recoverable revisions.
MAX_FILES = 512
MAX_DIRECTORIES = 512
MAX_HISTORY_BYTES = MAX_FILE_BYTES * 6 + 4096
_DEFAULT_LIMIT = object()
_LOCK = threading.RLock()
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


class WorkspaceError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


class _BrowserBehavior(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.signals = []
        self.in_script = False
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'script':
            script_type = (attrs.get('type') or '').lower().split(';', 1)[0].strip()
            self.in_script = script_type in ('', 'module') or script_type.endswith(('javascript', 'ecmascript'))
            if self.in_script:
                self.signals.append(('script', tuple(sorted(attrs.items()))))
        behavior = tuple(sorted((key, value) for key, value in attrs.items()
                                if key.startswith('on') or key in ('href', 'action', 'formaction')
                                and (value or '').lstrip().lower().startswith('javascript:')))
        if behavior:
            self.signals.append((tag, behavior))

    def handle_endtag(self, tag):
        if tag == 'script':
            self.in_script = False

    def handle_data(self, data):
        if self.in_script:
            self.signals.append(data)


def _browser_behavior_changed(path, before, after):
    if not path.startswith('sites/') or path.count('/') < 2:
        return False
    suffix = Path(path).suffix.lower()
    if suffix in ('.js', '.mjs'):
        return before != after
    if suffix in ('.html', '.htm', '.svg'):
        try:
            return _BrowserBehavior(before).signals != _BrowserBehavior(after).signals
        except (AssertionError, ValueError):
            return before != after
    return False


def _parts(path, *, directory=False):
    if directory and path == '.':
        return []
    if not isinstance(path, str) or not path or len(path) > 512:
        raise WorkspaceError('invalid_path', 'Supply a relative workspace path of 1-512 characters.')
    parts = path.split('/')
    if (path.startswith('/') or '\\' in path or ':' in path or len(parts) > 8
            or any(not p or p in ('.', '..', '.history', '.git') or p.startswith('.tmp-')
                   or len(p.encode('utf-8')) > 200 for p in parts)
            or any(ord(c) < 32 or ord(c) == 127 for c in path)):
        raise WorkspaceError('invalid_path', 'Only relative paths inside coding_workspace are allowed; links and internal paths are excluded.')
    return parts


@contextmanager
def _root():
    parent = os.open(PROJECT_PARENT, _DIR_FLAGS)
    try:
        try:
            os.mkdir(ROOT_NAME, mode=0o700, dir_fd=parent)
        except FileExistsError:
            pass
        root = os.open(ROOT_NAME, _DIR_FLAGS, dir_fd=parent)
        try:
            fcntl.flock(root, fcntl.LOCK_EX)
            yield root
        finally:
            os.close(root)
    finally:
        os.close(parent)


@contextmanager
def _directory(root, parts, *, create=False):
    current = os.dup(root)
    try:
        for part in parts:
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=current)
                except FileExistsError:
                    pass
            child = os.open(part, _DIR_FLAGS, dir_fd=current)
            os.close(current)
            current = child
        yield current
    finally:
        os.close(current)


def _read(parent, name, maximum=MAX_FILE_BYTES):
    fd = os.open(name, _FILE_FLAGS, dir_fd=parent)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise WorkspaceError('excluded_file', 'Only regular files with no hard links may be accessed.')
        if info.st_size > maximum:
            raise WorkspaceError('file_too_large', 'File exceeds the size limit.')
        with os.fdopen(fd, 'rb', closefd=False) as handle:
            data = handle.read(maximum + 1)
        if len(data) > maximum:
            raise WorkspaceError('file_too_large', 'File exceeds the size limit.')
        text = data.decode('utf-8')
        if '\0' in text:
            raise WorkspaceError('not_text', 'Only UTF-8 text without NUL bytes is supported.')
        return text
    finally:
        os.close(fd)


def _encode(text):
    if not isinstance(text, str) or '\0' in text:
        raise WorkspaceError('not_text', 'Supply UTF-8 text without NUL bytes.')
    data = text.encode('utf-8')
    if len(data) > MAX_FILE_BYTES:
        raise WorkspaceError('file_too_large', 'Maximum file size is 128 KiB.')
    return data


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _usage(root):
    total = files = directories = 0
    def walk(fd):
        nonlocal total, files, directories
        for name in os.listdir(fd):
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                directories += 1
                if directories > MAX_DIRECTORIES:
                    raise WorkspaceError('quota_exceeded', 'Workspace directory limit reached.')
                with _directory(fd, [name]) as child:
                    walk(child)
            else:
                files += 1
                total += info.st_size
                if files > MAX_FILES or total > MAX_TOTAL_BYTES:
                    raise WorkspaceError('quota_exceeded', 'Workspace storage limit reached, including revision history.')
    walk(root)
    return total, files, directories


def _quota(root, added_bytes, added_files=1, added_directories=0):
    total, files, directories = _usage(root)
    if (total + added_bytes > MAX_TOTAL_BYTES or files + added_files > MAX_FILES
            or directories + added_directories > MAX_DIRECTORIES):
        raise WorkspaceError('quota_exceeded', 'Workspace limit: 16 MiB, 512 files and 512 directories, including revisions.')


def _publish(parent, name, data, *, replace=False):
    """Publish in the same directory; create never replaces an existing entry."""
    temporary = '.tmp-' + uuid.uuid4().hex
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                 0o600, dir_fd=parent)
    try:
        with os.fdopen(fd, 'wb', closefd=False) as handle:
            handle.write(data)
            handle.flush()
            os.fsync(fd)
        if replace:
            os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
        else:
            # Linking a private temporary regular file atomically refuses an
            # existing destination, including a symlink inserted after validation.
            os.link(temporary, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
        try:
            os.unlink(temporary, dir_fd=parent)
        except FileNotFoundError:
            pass
        try:
            os.fsync(parent)
        except OSError as exc:
            raise WorkspaceError('durability_uncertain',
                'An entry was published but durable storage could not be confirmed. Read the current file before retrying.') from exc
    finally:
        os.close(fd)
        try:
            os.unlink(temporary, dir_fd=parent)
        except FileNotFoundError:
            pass


def _page(text, path, offset, limit, **extra):
    if (isinstance(offset, bool) or not isinstance(offset, int) or offset < 0
            or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= WORKSPACE_READ_LIMIT):
        raise WorkspaceError('invalid_range', f'offset must be non-negative; limit must be 1-{WORKSPACE_READ_LIMIT} characters.')
    content = text[offset:offset + limit]
    start_line = text.count('\n', 0, min(offset, len(text))) + 1
    while True:
        numbered = '\n'.join(f'{n}: {line}' for n, line in enumerate(content.splitlines(), start_line))
        end = offset + len(content)
        result = dict(ok=True, path=path, sha256=_sha(text), size_bytes=len(text.encode('utf-8')),
                      content=content, numbered_preview=numbered, offset=offset, start_line=start_line,
                      next_offset=end if end < len(text) else None, **extra)
        if len(json.dumps(result, ensure_ascii=False)) <= 11000:
            return result
        content = content[:max(1, len(content) // 2)]


def _diff(old, new, path):
    lines = list(itertools.islice(difflib.unified_diff(old.splitlines(keepends=True),
                 new.splitlines(keepends=True), fromfile=path + ' (before)', tofile=path + ' (after)'), 101))
    raw = ''.join(lines)
    return raw[:1800], len(lines) > 100 or len(raw) > 1800


def _list(root, parts, path, offset):
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise WorkspaceError('invalid_range', 'offset must be a non-negative integer.')
    with _directory(root, parts) as directory:
        names = sorted(n for n in os.listdir(directory) if n != '.history' and not n.startswith('.tmp-'))
        entries = []
        for name in names[offset:offset + 50]:
            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
            kind = ('directory' if stat.S_ISDIR(info.st_mode) else
                    'file' if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 else 'excluded')
            entries.append({'name': name, 'type': kind})
        end = offset + len(entries)
        return {'ok': True, 'path': path, 'entries': entries,
                'next_offset': end if end < len(names) else None}


def _find(root, parts, path, offset, limit):
    """Return a bounded recursive tree without following links."""
    if (isinstance(offset, bool) or not isinstance(offset, int) or offset < 0
            or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 4000):
        raise WorkspaceError('invalid_range', 'find offset must be non-negative and limit must be 1-4000.')
    limit = min(limit, 200)
    entries = []
    with _directory(root, parts) as start:
        def walk(directory, prefix, depth):
            if depth > 8 or len(entries) >= offset + limit + 1:
                return
            for name in sorted(os.listdir(directory)):
                if name == '.history' or name.startswith('.tmp-'):
                    continue
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                relative = '/'.join(filter(None, (prefix, name)))
                kind = ('directory' if stat.S_ISDIR(info.st_mode) else
                        'file' if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 else 'excluded')
                entries.append({'path': relative, 'name': name, 'type': kind})
                if kind == 'directory':
                    with _directory(directory, [name]) as child:
                        walk(child, relative, depth + 1)
                if len(entries) >= offset + limit + 1:
                    return
        walk(start, '' if path == '.' else path, len(parts))
    page = entries[offset:offset + limit]
    return {'ok': True, 'path': path, 'entries': page,
            'next_offset': offset + len(page) if len(entries) > offset + len(page) else None}


def _history(root, path, revision, offset, limit):
    try:
        history = os.open('.history', _DIR_FLAGS, dir_fd=root)
    except FileNotFoundError:
        if revision:
            raise WorkspaceError('not_found', 'Revision not found.')
        return {'ok': True, 'path': path, 'revisions': [], 'next_offset': None}
    try:
        if revision:
            if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{32}', revision):
                raise WorkspaceError('invalid_revision', 'Supply a revision ID returned by history or edit.')
            record = json.loads(_read(history, revision + '.json', MAX_HISTORY_BYTES))
            if record.get('path') != path or not isinstance(record.get('content'), str):
                raise WorkspaceError('not_found', 'Revision not found for this path.')
            return _page(record['content'], path, offset, limit, revision=revision, historical=True)
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise WorkspaceError('invalid_range', 'offset must be a non-negative integer.')
        records = []
        for name in sorted(os.listdir(history)):
            if not re.fullmatch(r'[0-9a-f]{32}\.json', name):
                continue
            record = json.loads(_read(history, name, MAX_HISTORY_BYTES))
            if record.get('path') == path:
                records.append({k: record[k] for k in ('revision', 'timestamp', 'sha256', 'result_sha256')})
        records.sort(key=lambda r: r['timestamp'], reverse=True)
        end = offset + min(10, max(0, len(records) - offset))
        return {'ok': True, 'path': path, 'revisions': records[offset:end],
                'next_offset': end if end < len(records) else None}
    finally:
        os.close(history)


def execute(operation, path='.', *, content=None, old_text=None, new_text=None,
            expected_sha256=None, offset=0, limit=_DEFAULT_LIMIT, revision=''):
    """All external entry points pass through this same confinement boundary."""
    try:
        if operation not in ('list', 'find', 'read', 'create', 'edit', 'history'):
            raise WorkspaceError('invalid_operation', 'Choose list, find, read, create, edit or history.')
        if limit is _DEFAULT_LIMIT:
            limit = WORKSPACE_READ_LIMIT if operation == 'read' else 2000
        parts = _parts(path, directory=operation in ('list', 'find'))
        with _LOCK, _root() as root:
            if operation == 'list':
                return _list(root, parts, path, offset)
            if operation == 'find':
                return _find(root, parts, path, offset, limit)
            if operation == 'history':
                return _history(root, path, revision, offset, limit)
            if operation == 'create':
                # Both fields describe the complete new text for a new file.
                # Never reinterpret edit anchors or conflicting supplied text.
                used_alias = content is None and old_text is None and isinstance(new_text, str)
                if used_alias:
                    content = new_text
                if not isinstance(content, str):
                    raise WorkspaceError('missing_content', 'Create requires the complete new file text in content (new_text is also accepted for a new file). Missing directories are created automatically; do not supply an invented hash.')
                data = _encode(content)
                # Count potential new parents conservatively before creating them.
                _quota(root, len(data), added_directories=len(parts) - 1)
                with _directory(root, parts[:-1], create=True) as parent:
                    _publish(parent, parts[-1], data)
                diff, truncated = _diff('', content, path)
                return dict(ok=True, operation='create', path=path, sha256=_sha(content),
                            size_bytes=len(data), diff=diff, diff_truncated=truncated,
                            browser_behavior_changed=_browser_behavior_changed(path, '', content),
                            input_note=('new_text used as complete create content; prefer content for create.' if used_alias else ''))
            with _directory(root, parts[:-1]) as parent:
                before = _read(parent, parts[-1])
                if operation == 'read':
                    return _page(before, path, offset, limit)
                if not isinstance(expected_sha256, str) or expected_sha256 != _sha(before):
                    raise WorkspaceError('stale_file', 'File version changed or hash missing. Read the current file before editing.')
                full_replacement = old_text is None and isinstance(new_text, str)
                if full_replacement:
                    # A current hash makes whole-file replacement as race-safe
                    # as an anchored edit while accommodating models that return
                    # a complete corrected file rather than a substring patch.
                    after = new_text
                else:
                    if not isinstance(old_text, str) or not old_text or not isinstance(new_text, str):
                        raise WorkspaceError('invalid_edit',
                            'Supply nonempty old_text and a string new_text, or omit old_text to replace the whole file using the latest expected_sha256.')
                    anchor = before.find(old_text)
                    if anchor < 0:
                        return {'ok': False, 'error_code': 'anchor_not_found', 'path': path,
                                'sha256': expected_sha256, 'matches': 0,
                                'message': 'old_text occurs zero times. Copy a unique excerpt verbatim from the '
                                           'existing read content, including whitespace. Read only if the '
                                           'needed range was not returned.'}
                    if before.find(old_text, anchor + 1) >= 0:
                        return {'ok': False, 'error_code': 'ambiguous_edit', 'path': path,
                                'sha256': expected_sha256,
                                'message': 'old_text occurs more than once. Copy a longer exact excerpt with '
                                           'surrounding text from the existing read content.'}
                    after = before.replace(old_text, new_text, 1)
                data = _encode(after)
                if after == before:
                    raise WorkspaceError('no_change', 'The replacement does not change the file. Reuse the current '
                                         'hash and exact anchor, and supply different new_text that implements the request.')
                identifier = uuid.uuid4().hex
                record = dict(revision=identifier, path=path, timestamp=datetime.now(timezone.utc).isoformat(),
                              sha256=_sha(before), result_sha256=_sha(after), content=before)
                backup = json.dumps(record, ensure_ascii=False).encode('utf-8')
                _quota(root, len(backup) + max(0, len(data) - len(before.encode('utf-8'))), added_directories=1)
                with _directory(root, ['.history'], create=True) as history:
                    _publish(history, identifier + '.json', backup)
                # Detect changes by external editors during backup creation too.
                if _sha(_read(parent, parts[-1])) != expected_sha256:
                    raise WorkspaceError('stale_file', 'File changed during editing; read it again.')
                _publish(parent, parts[-1], data, replace=True)
                diff, truncated = _diff(before, after, path)
                return dict(ok=True, operation='edit', path=path, sha256=_sha(after),
                            previous_sha256=_sha(before), revision=identifier, size_bytes=len(data),
                            diff=diff, diff_truncated=truncated,
                            browser_behavior_changed=_browser_behavior_changed(path, before, after),
                            input_note=('Whole-file replacement accepted with matching current hash.'
                                        if full_replacement else 'Exact anchored replacement accepted.'))
    except WorkspaceError as exc:
        return {'ok': False, 'error_code': exc.code, 'message': str(exc)}
    except FileExistsError:
        return {'ok': False, 'error_code': 'already_exists', 'message': 'Destination already exists. Read it and use edit; create never overwrites.'}
    except FileNotFoundError:
        if operation == 'history':
            return {'ok': False, 'error_code': 'not_found', 'message': 'Saved revision not found. Read the current file using its complete path. New files have no prior revisions until edited; use only revision IDs returned by history/edit, never invent one.'}
        return {'ok': False, 'error_code': 'not_found', 'message': 'Workspace file or directory not found. If the request is to create a new file, use create with its full content; parent directories are created automatically. Otherwise verify the requested path. Do not repeatedly list a missing directory.'}
    except (UnicodeError, json.JSONDecodeError):
        return {'ok': False, 'error_code': 'not_text', 'message': 'File is not valid UTF-8 text or revision data.'}
    except (OSError, ValueError, TypeError, KeyError):
        return {'ok': False, 'error_code': 'access_denied', 'message': 'Workspace access denied; links, special files and invalid paths are excluded.'}
