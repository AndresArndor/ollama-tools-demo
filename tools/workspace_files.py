"""Model-facing interface to the confined coding workspace."""
from workspace_filesystem import WORKSPACE_READ_LIMIT, execute

SCHEMA = {
    'type': 'function',
    'function': {
        'name': 'workspace_files',
        'description': (
            'Manage UTF-8 files inside coding_workspace only: list, recursively find, read, create, edit, or inspect history. '
            'When the exact project path is unknown, use find on "." once instead of walking directories one level at a time. '
            'Create makes missing parent directories automatically; do not list nonexistent parents repeatedly. '
            'Edits require the latest hash. Use one exact old_text match for a patch, or omit old_text and put '
            'the complete replacement file in new_text. No execution or deletion.'),
        'parameters': {
            'type': 'object',
            'properties': {
                'operation': {'type': 'string', 'enum': ['list', 'find', 'read', 'create', 'edit', 'history']},
                'path': {'type': 'string', 'description': 'Relative path; . lists root.'},
                'content': {'type': 'string', 'description': 'REQUIRED for create: complete new file text. No hash needed for create.'},
                'old_text': {'type': 'string', 'description': 'Unique exact text for a partial edit. Omit only for whole-file replacement.'},
                'new_text': {'type': 'string', 'description': 'Patch replacement, or the complete file when edit omits old_text; may be empty. Also accepted as complete create text when content is omitted.'},
                'expected_sha256': {'type': 'string', 'description': 'Latest read hash for edit.'},
                'offset': {'type': 'integer', 'description': ('Character offset for read (not a line number), or entry offset for list/find/history. '
                                                             'Follow next_offset only; next_offset null means the complete result was returned.'), 'default': 0},
                'limit': {'type': 'integer', 'description': (f'Read characters (1-{WORKSPACE_READ_LIMIT}). Omit for the largest bounded read; '
                                                             'set a smaller limit only for a specific slice. For find this is entries (1-200).')},
                'revision': {'type': 'string', 'description': 'History revision to read.'},
            },
            'required': ['operation', 'path'],
            'additionalProperties': False,
        },
    },
}
