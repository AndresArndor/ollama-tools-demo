import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chat_store
import debug_log
import main
from tools import (calculator, ham_radio_reference, list_directory, read_file,
                   weather_forecast, wikipedia_search)


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(calculator.execute("2 + 3 * 4")["result"], 14)

    def test_rejects_non_numeric_constants(self):
        self.assertFalse(calculator.execute("True + 2")["ok"])
        self.assertFalse(calculator.execute("'a' * 3")["ok"])

    def test_rejects_large_exponent(self):
        self.assertFalse(calculator.execute("2 ** 1000000")["ok"])


class HamRadioReferenceTests(unittest.TestCase):
    def test_exact_abbreviation_lookup(self):
        result = ham_radio_reference.execute("qrz")
        self.assertTrue(result["ok"])
        self.assertEqual(result["match_type"], "exact")
        self.assertEqual(result["entries"][0]["meaning"], "Who is calling me?")

    def test_multiple_terms_are_found_without_de_substring_noise(self):
        result = ham_radio_reference.execute("CQ, QRZ, DE")
        self.assertEqual({item["term"] for item in result["entries"]}, {"CQ", "QRZ", "DE"})

    def test_empty_query_returns_bounded_starter_list(self):
        result = ham_radio_reference.execute()
        self.assertEqual(result["match_type"], "starter_list")
        self.assertLessEqual(len(result["entries"]), 10)
        self.assertIn("73", {item["term"] for item in result["entries"]})

    def test_unknown_term_is_reported_without_invention(self):
        result = ham_radio_reference.execute("ZZZZZ")
        self.assertEqual(result["entries"], [])
        self.assertIn("No glossary match", result["note"])


class WeatherForecastTests(unittest.TestCase):
    def setUp(self):
        weather_forecast._GEOCODE_CACHE.clear()
        weather_forecast._FORECAST_CACHE.clear()

    def test_coordinates_use_primary_provider(self):
        primary = {"provider": "Open-Meteo", "current": {"temperature_2m": 20},
                   "hourly": [], "daily": []}
        with patch.object(weather_forecast, "_open_meteo_forecast", return_value=primary) as call:
            result = weather_forecast.execute(latitude=40.18, longitude=44.51, days=2)
        self.assertTrue(result["ok"])
        self.assertEqual(result["location"]["resolution_source"], "user coordinates")
        self.assertEqual(result["forecast"]["provider"], "Open-Meteo")
        call.assert_called_once()

    def test_secondary_provider_is_used_when_primary_fails(self):
        fallback = {"provider": "MET Norway Locationforecast", "current": {},
                    "hourly": [], "daily": []}
        with patch.object(weather_forecast, "_open_meteo_forecast",
                          side_effect=weather_forecast.requests.ConnectionError("offline")), \
             patch.object(weather_forecast, "_met_forecast", return_value=fallback):
            result = weather_forecast.execute(latitude=40.18, longitude=44.51)
        self.assertTrue(result["ok"])
        self.assertEqual(result["forecast"]["provider"], "MET Norway Locationforecast")
        self.assertIn("offline", result["provider_failures"][0])

    def test_missing_location_uses_labeled_network_location(self):
        place = {"name": "Yerevan", "latitude": 40.18, "longitude": 44.51,
                 "resolution_source": "ipwho.is", "approximate": True}
        with patch.object(weather_forecast, "_configured_location", return_value=None), \
             patch.object(weather_forecast, "_network_location", return_value=place), \
             patch.object(weather_forecast, "_open_meteo_forecast",
                          return_value={"provider": "Open-Meteo"}):
            result = weather_forecast.execute()
        self.assertTrue(result["location"]["approximate"])

    def test_configured_location_precedes_ip_geolocation(self):
        configured = {"name": "Nor Kharberd", "latitude": 40.0898, "longitude": 44.4792,
                      "resolution_source": "local weather configuration", "approximate": False}
        with patch.object(weather_forecast, "_configured_location", return_value=configured), \
             patch.object(weather_forecast, "_network_location") as network, \
             patch.object(weather_forecast, "_open_meteo_forecast",
                          return_value={"provider": "Open-Meteo"}):
            result = weather_forecast.execute()
        self.assertEqual(result["location"]["name"], "Nor Kharberd")
        network.assert_not_called()

    def test_named_location_prefers_configured_country(self):
        configured = {"country_code": "AM", "latitude": 40.09, "longitude": 44.48}
        armenian = {"name": "Սևան", "country": "Հայաստան", "country_code": "AM",
                    "latitude": 40.5485, "longitude": 44.9572, "country_bias": "AM"}
        with patch.object(weather_forecast, "_configured_location", return_value=configured), \
             patch.object(weather_forecast, "_open_meteo_geocode",
                          side_effect=LookupError("not found")) as primary, \
             patch.object(weather_forecast, "_nominatim_geocode", return_value=armenian) as secondary, \
             patch.object(weather_forecast, "_open_meteo_forecast",
                          return_value={"provider": "Open-Meteo", "hourly": [], "daily": []}):
            result = weather_forecast.execute(location="Севан", days=2)
        self.assertEqual(result["location"]["country_code"], "AM")
        primary.assert_called_once_with("Севан", "AM")
        secondary.assert_called_once_with("Севан", "AM")

    def test_weather_result_is_bounded_before_central_tool_handling(self):
        huge = {"provider": "Open-Meteo", "daily": [],
                "hourly": [{"time": str(i), "detail": "x" * 1000} for i in range(48)]}
        with patch.object(weather_forecast, "_open_meteo_forecast", return_value=huge):
            result = weather_forecast.execute(latitude=40.18, longitude=44.51, days=2)
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 13_500)
        self.assertIn("output_compaction_note", result["forecast"])

    def test_rejects_partial_coordinates(self):
        result = weather_forecast.execute(latitude=40.18)
        self.assertEqual(result["error_code"], "location_unavailable")


class FilesystemTests(unittest.TestCase):
    def test_blocks_traversal_and_history(self):
        self.assertFalse(read_file.execute("../../etc/passwd")["ok"])
        self.assertFalse(read_file.execute("history.log")["ok"])

    def test_bounded_read_metadata(self):
        result = read_file.execute("main.py")
        self.assertTrue(result["ok"])
        self.assertLessEqual(result["returned_chars"], read_file.MAX_CHARS)

    def test_directory_offset_validation(self):
        self.assertFalse(list_directory.execute(".", -1)["ok"])


class WikipediaTests(unittest.TestCase):
    def test_qualified_title_auto_selects_and_finds_topic_anywhere(self):
        candidates = [{"title": "Маркс (город)", "snippet": "", "page_id": 1,
                       "url": "https://example.test", "exact_title_match": False}]
        article = "Введение без нужных сведений.\n\nПромышленность\nВ городе работают крупные заводы."
        with patch("tools.wikipedia_search._search", return_value=candidates), \
                patch("tools.wikipedia_search._article", return_value=article):
            result = wikipedia_search.execute("Маркс (город) заводы", full_text=True)
        self.assertFalse(result["requires_selection"])
        self.assertEqual(result["matched_title"], "Маркс (город)")
        self.assertEqual(result["content_kind"], "focused_article_passages")
        self.assertIn("заводы", result["extract"])

    def test_entity_query_removes_search_intent(self):
        self.assertEqual(wikipedia_search._entity_query(
            "Маркс, Саратовская область дата основания"),
            "Маркс, Саратовская область")

    def test_ambiguous_entity_requires_selection(self):
        candidates = [
            {"title": "Венлафаксин", "snippet": "", "page_id": 1,
             "url": "u", "exact_title_match": False},
            {"title": "Цефалексин", "snippet": "", "page_id": 2,
             "url": "v", "exact_title_match": False},
        ]
        with patch.object(wikipedia_search, "_search", return_value=candidates):
            result = wikipedia_search.execute("Велаксин")
        self.assertTrue(result["requires_selection"])
        self.assertNotIn("matched_title", result)

    def test_selection_must_come_from_candidates(self):
        candidates = [{"title": "A", "snippet": "", "page_id": 1,
                       "url": "u", "exact_title_match": False}]
        with patch.object(wikipedia_search, "_search", return_value=candidates):
            result = wikipedia_search.execute("x", selected_title="B")
        self.assertEqual(result["error_code"], "invalid_selection")


class HistoryAndProtocolTests(unittest.TestCase):
    def setUp(self):
        router = patch.object(main, 'plan_tool_route', return_value={'mode': 'reasoning'})
        router.start(); self.addCleanup(router.stop)

    def test_diagnostic_log_overwrites_previous_dialog_and_keeps_full_data(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(debug_log, "DEBUG_LOG_FILE", Path(directory) / "debug.log"), \
             patch.object(debug_log.DiagnosticLog, "capture_host_state"):
            first = debug_log.DiagnosticLog("first secret prompt", "large-model", {})
            first.event("tool_raw_result", {"content": "x" * 20_000})
            second = debug_log.DiagnosticLog("second prompt", "small-model", {})
            first.event("late_event", "must not leak into the new dialog")
            archive = first.path.read_text(encoding="utf-8")
            self.assertIn("first secret prompt", archive)
            self.assertIn("must not leak", archive)
            self.assertIn("x" * 20_000, archive)
            second.event("thinking", "private reasoning")
            content = (Path(directory) / "debug.log").read_text(encoding="utf-8")

        self.assertNotIn("first secret prompt", content)
        self.assertNotIn("must not leak", content)
        self.assertIn("second prompt", content)
        self.assertIn("private reasoning", content)

    def test_run_retries_unresolved_wikipedia_selection(self):
        schema = {"type": "function", "function": {"name": "wikipedia_search",
                  "parameters": {"type": "object", "properties": {
                      "query": {"type": "string"}, "selected_title": {"type": "string"}},
                      "required": ["query"]}}}
        results = [
            {"ok": True, "requires_selection": True,
             "candidates": [{"title": "Маркс (город)", "snippet": "Саратовской области"}]},
            {"ok": True, "requires_selection": False, "matched_title": "Маркс (город)",
             "extract": "Основан 27 августа 1765 года"},
        ]
        dispatch = unittest.mock.Mock(side_effect=results)
        calls = [
            {"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "1",
             "function": {"name": "wikipedia_search", "arguments": {"query": "Маркс"}}}]}},
            {"message": {"role": "assistant", "content": "В статье даты нет"}},
            {"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "2",
             "function": {"name": "wikipedia_search", "arguments": {
                 "query": "Маркс", "selected_title": "Маркс (город)"}}}]}},
            {"message": {"role": "assistant", "content": "Основан 27 августа 1765 года"}},
        ]
        details = {}
        with patch.object(main, "load_tools", return_value=([schema], {"wikipedia_search": dispatch})), \
             patch.object(main, "_ollama_chat", side_effect=calls):
            answer = main.run("Используй Википедию: когда основан Маркс?", "test", think=False,
                              log_enabled=False, run_details=details)

        self.assertEqual(answer, "Основан 27 августа 1765 года")
        self.assertEqual(dispatch.call_count, 2)
        self.assertTrue(any(item["status"] == "unresolved_selection_retry"
                            for item in details["tool_trace"]))
        self.assertEqual(details["model_calls"], 4)
        self.assertEqual(details["prompt_tokens_by_call"], [0, 0, 0, 0])
        self.assertFalse(any("Protocol correction" in str(message)
                             for message in details["messages"]))

    def test_router_can_be_disabled_without_removing_tools(self):
        schema = {"type": "function", "function": {"name": "calculator",
                  "parameters": {"type": "object", "properties": {}}}}
        seen = []
        def answer(_session, payload, *_args, **_kwargs):
            seen.append(payload)
            return {"message": {"role": "assistant", "content": "Direct answer"}}
        with patch.object(main, "load_tools", return_value=([schema], {"calculator": lambda **_: {}})), \
             patch.object(main, "plan_tool_route") as router, \
             patch.object(main, "_ollama_chat", side_effect=answer):
            result = main.run("Explain an idea", "test", router_disabled=True,
                              think=False, log_enabled=False, console_output=False)
        self.assertEqual(result, "Direct answer")
        router.assert_not_called()
        self.assertEqual(seen[0]["tools"], [schema])

    def test_disabling_tools_blocks_routing_and_model_tool_calls(self):
        call = {'function': {'name': 'calculator', 'arguments': {'expression': '2+2'}}}
        history = [{'role': 'assistant', 'content': '', 'tool_calls': [call]},
                   {'role': 'tool', 'content': '4'}]
        reply = {'message': {'role': 'assistant', 'content': 'Direct answer', 'tool_calls': [call]}}
        details = {}
        with patch.object(main, 'load_tools') as loader, patch.object(main, 'plan_tool_route') as router, \
             patch.object(main, '_ollama_chat', return_value=reply) as model:
            result = main.run('Explain an idea', 'test', tools_disabled=True, prior_messages=history,
                              think=False, log_enabled=False, console_output=False, run_details=details)
        self.assertEqual(result, 'Direct answer')
        loader.assert_not_called()
        router.assert_not_called()
        payload = model.call_args.args[1]
        self.assertNotIn('tools', payload)
        self.assertTrue(all('tool_calls' not in message and message['role'] != 'tool'
                            for message in payload['messages']))
        self.assertEqual(details['tools_used'], [])

    def test_raw_chat_omits_instructions_and_tool_payloads(self):
        history = [
            {'role': 'system', 'content': 'Stored instructions'},
            {'role': 'user', 'content': 'Earlier question'},
            {'role': 'tool', 'content': 'Tool result'},
            {'role': 'assistant', 'content': 'Earlier answer', 'thinking': 'Internal text'},
        ]
        reply = {'message': {'role': 'assistant', 'content': 'Answer'}}
        requests_seen = []
        def capture(_session, payload, *_args):
            requests_seen.append({**payload, 'messages': list(payload['messages'])})
            return reply
        with patch.object(main, 'load_tools') as loader, patch.object(main, 'plan_tool_route') as router, \
             patch.object(main, '_ollama_chat_once', side_effect=capture):
            self.assertEqual(main.run('Current question', 'test', raw_mode=True, coding_mode=True,
                prior_messages=history, think=False, log_enabled=False, console_output=False), 'Answer')
        loader.assert_not_called()
        router.assert_not_called()
        payload, = requests_seen
        self.assertNotIn('_raw_mode', payload)
        self.assertNotIn('tools', payload)
        self.assertEqual(payload['messages'], [
            {'role': 'user', 'content': 'Earlier question'},
            {'role': 'assistant', 'content': 'Earlier answer'},
            {'role': 'user', 'content': 'Current question'},
        ])

    def test_wikipedia_retry_budget_is_per_lookup_target(self):
        def lookup(query, **kwargs):
            if query == 'Related':
                return {'ok': True, 'requires_selection': False, 'matched_title': 'Related'}
            return {'ok': False, 'error_code': 'not_found', 'original_query': query}

        def call(**arguments):
            return {'message': {'role': 'assistant', 'tool_calls': [
                {'function': {'name': 'wikipedia_search', 'arguments': arguments}}]}}

        for query, expected in (('Different title', 'completed'), ('  FIRST title  ', 'no_progress')):
            with self.subTest(query=query):
                details = {}
                replies = [call(query='First title'), call(query='Related'), call(query=query, lang='ru'),
                           {'message': {'role': 'assistant', 'content': 'The sources are limited.'}}]
                with patch.object(main, 'load_tools', return_value=(
                        [wikipedia_search.SCHEMA], {'wikipedia_search': lookup})), \
                     patch.object(main, '_ollama_chat', side_effect=replies) as model:
                    main.run('Explain this topic.', 'test', router_disabled=True, log_enabled=False,
                             console_output=False, run_details=details)
                self.assertEqual(details['stop_reason'], expected)
                self.assertEqual('tools' in model.call_args.args[1], expected == 'completed')

    def test_text_tool_call_recovery_accepts_only_exact_or_json_fenced_envelopes(self):
        schema = {"type": "function", "function": {"name": "calculator",
                  "parameters": {"type": "object", "properties": {
                      "expression": {"type": "string"}}, "required": ["expression"]}}}
        schemas = {'calculator': schema}
        valid = main._recover_text_tool_call({'content': json.dumps({
            'name': 'calculator', 'arguments': {'expression': '2+2'}})}, schemas)
        self.assertEqual(valid['function']['name'], 'calculator')
        self.assertEqual(valid['function']['arguments'], {'expression': '2+2'})
        fenced = main._recover_text_tool_call({'content':
            '```json\n{"name":"calculator","arguments":{"expression":"2+2"}}\n```'}, schemas)
        self.assertEqual(fenced['function']['arguments'], {'expression': '2+2'})
        rejected = (
            'Use this: {"name":"calculator","arguments":{"expression":"2+2"}}',
            'Here you go:\n```json\n{"name":"calculator","arguments":{"expression":"2+2"}}\n```',
            '```python\n{"name":"calculator","arguments":{"expression":"2+2"}}\n```',
            '{not json}',
            json.dumps({'name': 'unknown', 'arguments': {}}),
            json.dumps({'name': 'calculator', 'arguments': {}}),
            json.dumps({'name': 'calculator', 'arguments': {'expression': '2+2'}, 'extra': True}),
        )
        for content in rejected:
            with self.subTest(content=content):
                self.assertIsNone(main._recover_text_tool_call({'content': content}, schemas))

    def test_disabled_router_does_not_force_tools_from_subject_words(self):
        schema = {"type": "function", "function": {"name": "weather_forecast",
                  "parameters": {"type": "object", "properties": {}}}}
        details = {}
        def answer(_session, payload, *_args, **_kwargs):
            self.assertEqual(payload["tools"], [schema])
            return {"message": {"role": "assistant",
                                 "content": "Local and cloud trade-offs."}}
        with patch.object(main, "load_tools", return_value=([schema], {"weather_forecast": lambda **_: {}})), \
             patch.object(main, "plan_tool_route") as router, \
             patch.object(main, "_ollama_chat", side_effect=answer):
            result = main.run("Compare a local LLM with a commercial cloud one", "test",
                              router_disabled=True, think=False, log_enabled=False,
                              console_output=False, run_details=details)
        self.assertEqual(result, "Local and cloud trade-offs.")
        self.assertEqual(details["stop_reason"], "completed")
        self.assertEqual(details["model_calls"], 1)
        router.assert_not_called()

    def test_ollama_chat_streams_and_assembles_thinking_and_content(self):
        lines = [
            b'{"message":{"role":"assistant","thinking":"why "},"done":false}',
            b'{"message":{"role":"assistant","thinking":"now","content":"answer "},"done":false}',
            b'{"message":{"role":"assistant","content":"done"},"done":true,"eval_count":2}',
        ]
        response = unittest.mock.Mock()
        response.iter_lines.return_value = iter(lines)
        session = unittest.mock.Mock()
        session.post.return_value = response
        thoughts, content = [], []

        result = main._ollama_chat(session, {"model": "test"}, 10,
                                   thoughts.append, content.append)

        self.assertEqual(result["message"]["thinking"], "why now")
        self.assertEqual(result["message"]["content"], "answer done")
        self.assertEqual(thoughts, ["why ", "now"])
        self.assertEqual(content, ["answer ", "done"])
        self.assertTrue(session.post.call_args.kwargs["stream"])
        self.assertTrue(session.post.call_args.kwargs["json"]["stream"])

    def test_embedded_think_tags_are_removed_from_visible_answer(self):
        lines = [
            b'{"message":{"role":"assistant","content":"\\\"\\n<think>private reasoning</think>\\nFinal answer."},"done":true}',
        ]
        response = unittest.mock.Mock();response.iter_lines.return_value = iter(lines)
        session = unittest.mock.Mock();session.post.return_value = response
        thoughts=[]
        result = main._ollama_chat(session, {"model":"legacy"}, 10, thoughts.append)
        self.assertEqual(result['message']['thinking'], 'private reasoning')
        self.assertEqual(result['message']['content'], 'Final answer.')
        self.assertEqual(thoughts, ['private reasoning'])

    def test_history_skips_corrupt_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            history = Path(directory) / "history.log"
            history.write_text('{"instruction":"a","answer":"b"}\nnot-json\n', encoding="utf-8")
            with patch.object(main, "HISTORY_FILE", history):
                entries, invalid = main._read_history()
        self.assertEqual(len(entries), 1)
        self.assertEqual(invalid, 1)

    def test_argument_parser_accepts_json_string(self):
        self.assertEqual(main._parse_arguments('{"x": 1}'), {"x": 1})

    def test_cli_rejects_zero_counts(self):
        with self.assertRaises(SystemExit):
            main.parse_args(["--history", "0"])

    def test_cli_uses_extended_ollama_timeout_by_default(self):
        args = main.parse_args(["test instruction"])
        self.assertEqual(args.timeout, 600)

    def test_tool_result_preserves_call_identity(self):
        message = main._tool_result_message({"id": "abc"}, "calculator", "{}")
        self.assertEqual(message["tool_name"], "calculator")
        self.assertEqual(message["tool_call_id"], "abc")

    def test_committed_workspace_write_receipt_omits_duplicated_diff(self):
        result = {'ok': True, 'operation': 'edit', 'path': 'game.py',
                  'sha256': 'a' * 64, 'revision': 'rev', 'size_bytes': 100,
                  'diff': 'very large diff contents'}
        compact = json.loads(main._model_tool_result('workspace_files', result,
                                                     json.dumps(result)))
        self.assertTrue(compact['change_confirmed'])
        self.assertEqual(compact['sha256'], 'a' * 64)
        self.assertNotIn('diff', compact)

    def test_unresolved_selection_fallback_lists_candidates(self):
        answer = main._selection_request({"wikipedia_search": {
            "candidates": [{"title": "Маркс (город)"}]}})
        self.assertIn("not the source content", answer)
        self.assertIn("Маркс (город)", answer)

    def test_safe_city_selection_uses_unique_matching_city(self):
        result = {"candidates": [
            {"title": "Маркс (город)"}, {"title": "Маркс, Карл"},
        ]}
        selected = main._safe_wikipedia_city_selection(
            "Найди дату основания города Маркс", result)
        self.assertEqual(selected, "Маркс (город)")

    def test_safe_city_selection_does_not_guess_without_city_qualifier(self):
        result = {"candidates": [{"title": "Маркс (город)"}]}
        self.assertIsNone(main._safe_wikipedia_city_selection("Расскажи о Марксе", result))

    def test_explicit_wikipedia_request_is_detected(self):
        requested = main._explicitly_requested_tools(
            "Используй тул Википедии", {"wikipedia_search", "calculator"})
        self.assertEqual(requested, {"wikipedia_search"})

    def test_factual_lookup_intent_is_left_to_the_router(self):
        requested = main._explicitly_requested_tools(
            "Попробуй найти дату основания города Маркс ещё раз",
            {"wikipedia_search", "calculator"})
        self.assertEqual(requested, set())

    def test_arithmetic_intent_is_left_to_the_router(self):
        requested = main._explicitly_requested_tools(
            "What is 17 * 23?", {"wikipedia_search", "calculator"})
        self.assertEqual(requested, set())

    def test_natural_language_calculation_routes_to_calculator(self):
        requested = main._explicitly_requested_tools(
            "Посчитай 15 процентов от 240", {"calculator"})
        self.assertEqual(requested, set())

    def test_weather_intent_is_left_to_the_router(self):
        requested = main._explicitly_requested_tools(
            "Будет ли завтра дождь в Ереване?", {"weather_forecast", "wikipedia_search"})
        self.assertEqual(requested, set())

    def test_weather_measurement_routes_to_weather_tool(self):
        for instruction in ("Humidity in Yerevan?", "Влажность в Ереване?", "Խոնավությունը Երևանում՞"):
            requested = main._explicitly_requested_tools(
                instruction, {"weather_forecast", "wikipedia_search"})
            self.assertEqual(requested, set())

    def test_subject_words_do_not_become_explicit_tool_requests(self):
        for instruction in (
                "Compare a local LLM with a commercial cloud one",
                "Explain cloud storage and atmospheric pressure",
                "Read_file-like APIs and calculator design"):
            requested = main._explicitly_requested_tools(
                instruction, {"weather_forecast", "read_file", "calculator"})
            self.assertEqual(requested, set())

    def test_exact_tool_names_remain_explicit(self):
        requested = main._explicitly_requested_tools(
            "Use weather_forecast, then calculator", {"weather_forecast", "calculator"})
        self.assertEqual(requested, {"weather_forecast", "calculator"})

    def test_iso_date_does_not_route_to_calculator(self):
        requested = main._explicitly_requested_tools(
            "Что произошло 2026-08-24?", {"calculator", "wikipedia_search"})
        self.assertNotIn("calculator", requested)

    def test_chat_model_defaults_to_stored_model(self):
        args = main.parse_args(["--chat", "saved"])
        self.assertIsNone(args.model)

    def test_non_chat_prompt_enables_line_editing_before_input(self):
        events = []
        with patch.object(main, "configure_line_editing",
                          side_effect=lambda: events.append("readline") or True), \
             patch("builtins.input", side_effect=lambda prompt: events.append("input") or "hello"):
            args = main.parse_args([])
        self.assertEqual(events, ["readline", "input"])
        self.assertEqual(args.instruction, "hello")

    def test_summary_validation_rejects_incomplete_output(self):
        with self.assertRaises(ValueError):
            main._validate_summary({"theme": []})


class ChatStoreTests(unittest.TestCase):
    def test_chat_round_trip_and_protocol_context(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
                chat_store, "CHAT_DIR", Path(directory)):
            chat = chat_store.load_chat("research", "model")
            turn = {
                "messages": [
                    {"role": "user", "content": "calculate"},
                    {"role": "assistant", "thinking": "private", "content": "",
                     "tool_calls": [{"id": "1", "function": {"name": "calculator",
                                                               "arguments": {"expression": "2+2"}}}]},
                    {"role": "tool", "tool_name": "calculator", "tool_call_id": "1",
                     "content": '{"ok":true,"result":4}'},
                    {"role": "assistant", "content": "4"},
                ],
                "elapsed_seconds": 1.2, "prompt_tokens": 6,
                "generated_tokens": 4, "total_tokens": 10,
            }
            chat_store.append_turn(chat, turn)
            loaded = chat_store.load_chat("research", "other")
            messages, turns = chat_store.context_messages(loaded)

        self.assertEqual(turns, 1)
        self.assertEqual(loaded["stats"]["total_tokens"], 10)
        self.assertEqual(messages[2]["tool_call_id"], "1")
        self.assertEqual(messages[2]["content"], '{"ok":true,"result":4}')
        self.assertNotIn("thinking", messages[1])

    def test_chat_id_blocks_paths(self):
        with self.assertRaises(ValueError):
            chat_store.validate_chat_id("../outside")

    def test_chat_cli_does_not_prompt_for_instruction(self):
        args = main.parse_args(["--chat", "test"])
        self.assertEqual(args.chat, "test")
        self.assertIsNone(args.instruction)

    def test_line_editing_configuration_is_nonfatal(self):
        self.assertIsInstance(main.configure_line_editing(), bool)

    def test_compacted_context_keeps_summary_then_recent_turns(self):
        chat = {"turns": [
            {"messages": [{"role": "user", "content": "old"}]},
            {"messages": [{"role": "user", "content": "recent"}]},
        ], "summary": {"through_turn": 0, "data": {"theme": ["topic"]},
                        "source_ledger": []}}
        messages, turns = chat_store.context_messages(chat)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("rolling_chat_memory", messages[0]["content"])
        self.assertEqual(messages[1]["content"], "recent")
        self.assertEqual(turns, 1)

    def test_failed_empty_turn_is_excluded_from_context(self):
        chat = {"turns": [
            {"answer": "ok", "messages": [{"role": "user", "content": "good"}]},
            {"answer": "[модель не вернула текстовый ответ]", "messages": [
                {"role": "user", "content": "failed"}]},
        ]}
        messages, turns = chat_store.context_messages(chat)
        self.assertEqual(turns, 1)
        self.assertEqual([message["content"] for message in messages], ["good"])

    def test_source_ledger_hashes_exact_tool_result(self):
        turns = [{"messages": [{"role": "tool", "tool_name": "wikipedia_search",
                  "content": '{"matched_title":"A","url":"u","offset":0}'}]}]
        ledger = chat_store.source_ledger(turns, 3)
        self.assertEqual(ledger[0]["turn"], 3)
        self.assertEqual(ledger[0]["matched_title"], "A")
        self.assertEqual(len(ledger[0]["result_sha256"]), 64)

    def test_source_ledger_keeps_scalar_evidence(self):
        turns = [{"messages": [{"role": "tool", "tool_name": "calculator",
                  "content": '{"ok":true,"result":4}'}]}]
        ledger = chat_store.source_ledger(turns, 0)
        self.assertEqual(ledger[0]["evidence"]["result"], 4)


if __name__ == "__main__":
    unittest.main()
