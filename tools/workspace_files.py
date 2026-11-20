"""Model-facing interface to the confined coding workspace."""
from workspace_filesystem import execute

SCHEMA = {
    'type': 'function',
    'function': {
        'name': 'workspace_files',
        'description': (
            'Manage UTF-8 files inside coding_workspace only: list, read, create, edit, or inspect history. '
            'Create makes missing parent directories automatically; do not list nonexistent parents repeatedly. '
            'Edits require the latest hash and one exact old_text match; no execution or deletion.'),
        'parameters': {
            'type': 'object',
            'properties': {
                'operation': {'type': 'string', 'enum': ['list', 'read', 'create', 'edit', 'history']},
                'path': {'type': 'string', 'description': 'Relative path; . lists root.'},
                'content': {'type': 'string', 'description': 'REQUIRED for create: complete new file text. No hash needed for create.'},
                'old_text': {'type': 'string', 'description': 'Unique exact text for edit.'},
                'new_text': {'type': 'string', 'description': 'Edit replacement; may be empty. Also accepted as complete create text when content is omitted.'},
                'expected_sha256': {'type': 'string', 'description': 'Latest read hash for edit.'},
                'offset': {'type': 'integer', 'description': 'Read/list/history offset.', 'default': 0},
                'limit': {'type': 'integer', 'description': 'Read chars, 1-4000.', 'default': 2000},
                'revision': {'type': 'string', 'description': 'History revision to read.'},
            },
            'required': ['operation', 'path'],
            'additionalProperties': False,
        },
    },
}
