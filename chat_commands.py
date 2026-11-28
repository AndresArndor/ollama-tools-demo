"""Application commands shared by web, reader and interactive CLI clients."""
import json

from chat_store import context_messages, save_chat

HELP = """Chat commands (handled by the app, not the model):
/compact — summarize older successful turns; keep the newest four and full history.
/context — inspect the next request's saved context and estimated size.
/changes [path] — recorded workspace writes and diff previews in this chat.
/instructions — show this chat's persistent instructions.
/instructions set TEXT — replace instructions (up to 8,000 characters).
/instructions clear — remove instructions.
/help — show this list.
Commands do not become model context. No shell commands are executed."""


def context_report(chat):
    import main
    messages, turns = context_messages(chat)
    schemas = []
    if not chat.get('tools_disabled'):
        schemas, _ = main.load_tools(diagnostics=False, coding_mode=bool(chat.get('coding_mode')))
    if chat.get('model_capabilities') is not None and 'tools' not in chat['model_capabilities']:
        schemas = []
    payload = {'messages': [{'role': 'system', 'content': main.build_system_prompt(
        available_tools=[s['function']['name'] for s in schemas])}] + messages, 'tools': schemas}
    summary = chat.get('summary') or {}
    saved_turns = sum(turn.get('stop_reason') != 'generating' for turn in chat.get('turns', []))
    return ('Context for the next request (before the new message):\n'
            f'Model: {chat.get("model", "unknown")}\n'
            f'Estimated input: {main.estimated_input_tokens(payload):,} tokens; '
            f'window: {chat.get("context_tokens", main.DEFAULT_CONTEXT_TOKENS):,}\n'
            f'Recent whole turns included: {turns}; saved history: {saved_turns}\n'
            f'Summary: {"through saved turn " + str(summary["through_turn"] + 1) if summary else "none"}\n'
            f'Persistent instructions: {len(chat.get("instructions", ""))} characters\n'
            f'Tools: {", ".join(s["function"]["name"] for s in schemas) or "none"}\n'
            f'Images in retained messages: {sum(len(m.get("images", [])) for m in messages)}\n'
            'Thinking and command replies are excluded. Estimates vary with the next request and model.\n\n'
            'Summary contents:\n' + (json.dumps(summary.get('data'), ensure_ascii=False, indent=2)
                                     if summary else '(none)'))


def execute_command(chat, text, *, model=None, device='cpu', settings=None,
                    cancel_event=None, persist=True):
    import main
    command, _, argument = text.strip().partition(' ')
    command, argument = command.lower(), argument.strip()
    if command == '/help' and not argument:
        return HELP
    if command == '/context' and not argument:
        return context_report(chat)
    if command == '/instructions':
        if not argument:
            return 'Instructions for this chat:\n' + (chat.get('instructions') or '(none)')
        if argument == 'clear':
            chat.pop('instructions', None)
        elif argument.startswith('set ') and argument[4:].strip() and len(argument[4:].strip()) <= 8000:
            chat['instructions'] = argument[4:].strip()
        else:
            return 'Use /instructions, /instructions set TEXT (1–8,000 characters), or /instructions clear.'
        if persist:
            save_chat(chat)
        return 'Chat instructions saved.' if persist else 'Chat instructions updated for this CLI session.'
    if command == '/changes':
        entries = []
        for index, turn in enumerate(chat.get('turns', [])):
            for event in turn.get('tool_trace', []):
                receipt = event.get('workspace') or {}
                if (receipt.get('ok') and receipt.get('operation') in ('create', 'edit')
                        and (not argument or receipt.get('path') == argument)):
                    entries.append(f'Turn {index + 1}: {receipt.get("operation")} {receipt.get("path")}\n'
                                   + receipt.get('diff', '(no diff recorded)')
                                   + ('\n[Diff preview truncated]' if receipt.get('diff_truncated') else ''))
        return ('Recorded workspace changes in this chat, including incomplete/alternate attempts.\n'
                'These are saved operation receipts, not a comparison with current disk contents.\n\n'
                + '\n\n'.join(entries[-30:])
                + ('\n[Showing latest 30 operations; use /changes path to filter.]' if len(entries) > 30 else '')) if entries else 'No recorded workspace writes in this chat' + (f' for {argument}.' if argument else '.')
    if command == '/compact' and not argument:
        if not persist:
            return '/compact requires saved chat history; unavailable with --no-log.'
        from chat_store import compaction_batch
        if compaction_batch(chat, force=True) is None:
            return 'Nothing older to compact. The newest four successful turns stay verbatim.'
        settings = settings or {}
        limit = chat.get('context_tokens', main.DEFAULT_CONTEXT_TOKENS)
        from context_memory import check_context_memory
        memory = check_context_memory(model or chat['model'], limit, main.OLLAMA_URL)
        if not memory['allowed']:
            return 'Compaction deferred: ' + memory['reason']
        before = main.estimated_input_tokens({'messages': context_messages(chat)[0]})
        failure_details = {}
        if not main.compact_chat(chat, model or chat['model'], settings.get('timeout', 600),
                                 settings.get('keep_alive', '15m'), force=True, device=device,
                                 context_tokens=limit, cancel_event=cancel_event, failure_details=failure_details):
            return 'Compaction skipped: ' + failure_details.get('reason', 'The model did not return a valid summary.') + ' Existing context and full history are unchanged.'
        after = main.estimated_input_tokens({'messages': context_messages(chat)[0]})
        return f'Compacted saved context: approximately {before:,} → {after:,} tokens. Full conversation remains accessible; newest four successful turns stay verbatim.'
    return 'Unknown command or arguments. Use /help for supported commands.'
