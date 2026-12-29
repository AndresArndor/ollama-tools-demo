"""Opt-in browser checks. All requests stay inside the fixture, including test alerts."""
import json
import os
import unittest
from urllib.parse import urlsplit

from camera_monitor import RULE_DEFAULTS
import web_app


@unittest.skipUnless(os.getenv('OLLAMA_BROWSER_TESTS') == '1', 'Opt-in real browser checks')
class NotificationBrowserTests(unittest.TestCase):
    def setUp(self):
        from playwright.sync_api import sync_playwright

        playwright = self.enterContext(sync_playwright())
        if os.path.isfile(playwright.firefox.executable_path):
            browser = playwright.firefox.launch()
        else:
            browser = playwright.chromium.launch(channel='chromium', chromium_sandbox=True)
        self.addCleanup(browser.close)
        self.errors = []
        self.page = browser.new_page()
        self.page.on('pageerror', lambda error: self.errors.append(str(error)))
        self.page.set_default_timeout(4000)
        self.client = web_app.app.test_client()
        self.cameras = [
            dict(id=name, name=name, type='rtsp', host='192.168.0.8', port=554, model='vision',
                 status='Idle', rules=[dict(RULE_DEFAULTS, id='r', prompt='Observe')], destinations=[])
            for name in ('Entrance', 'Garden')
        ]
        self.requests = []
        self.remote = False
        self.page.route('**/*', self.route)
        self.page.add_init_script("""window.rings = 0;
            window.AudioContext = class {
                state = 'running';
                createOscillator() {
                    window.rings++;
                    return {frequency:{setValueAtTime(){}},connect(){},start(){},stop(){}};
                }
                createGain() {
                    return {gain:{setValueAtTime(){},exponentialRampToValueAtTime(){}},connect(){}};
                }
            };""")
        self.page.goto('http://localhost/')

    def route(self, route):
        path = urlsplit(route.request.url).path
        if path in ('/', '/static/app.js', '/static/app.css'):
            with self.client.get(path) as response:
                return route.fulfill(body=response.data, content_type=response.content_type)
        self.requests.append(path)
        if path == '/api/chats/demo/messages':
            return route.fulfill(body=json.dumps(self.event) + '\n', content_type='application/x-ndjson')
        if path.startswith('/api/cameras/') and route.request.method == 'PUT':
            camera = next(c for c in self.cameras if path.endswith('/' + c['id']))
            self.update = route.request.post_data_json
            camera.update(self.update)
            return route.fulfill(json=camera)
        if path == '/api/pagers' and self.remote:
            return route.fulfill(status=403, json={'error': 'Local only'})
        watches = [dict(id='bip', name='Bip', connected=True, completion_alerts=True)]
        pagers = [dict(id='desk', name='Desk', enabled=True, completion_alerts=True, completion_mode='reply')]
        targets = dict(telegram=[23, 24], telegram_enabled=True, watches=watches, pagers=pagers)
        data = {
            '/api/config': dict(models=['vision'], processor_mode=True),
            '/api/models/capabilities': dict(capabilities=['vision']),
            '/api/chats': dict(chats=[]),
            '/api/settings/processor': dict(settings=dict(enabled=False), models=[],
                                            processors=dict(active={}, waiting=[])),
            '/api/watches': dict(watches=watches),
            '/api/pagers': dict(pagers=pagers, deliveries=[], connection={}),
            '/api/cameras': dict(cameras=self.cameras, targets=targets),
            '/api/camera-prompts': dict(prompts=[]),
            '/api/telegram': dict(configurable=False),
        }
        route.fulfill(json=data.get(path, {}))

    def open_menu(self, button):
        if self.page.is_visible('.history-toggle'):
            self.page.click('.history-toggle')
        self.page.click('#more-menu summary')
        self.page.click('#' + button + '-button')

    def notifications(self):
        self.open_menu('settings')
        self.page.click('#notifications-button')
        self.page.wait_for_selector('#notification-cameras summary')

    def test_sound(self):
        page = self.page

        def reply(kind, **data):
            self.event = dict(type=kind, data=data)
            page.evaluate("async () => {state.chat='demo'; await generateTurn({text:'Hello'});}")
            return page.evaluate('window.rings')

        self.notifications()
        self.assertTrue(page.is_checked('#completion-sound'))
        self.assertGreater(reply('done', success=True), 0)
        page.uncheck('#completion-sound')
        page.reload()
        self.notifications()
        self.assertFalse(page.is_checked('#completion-sound'))
        self.assertEqual(reply('done', success=True), 0)
        page.click('#completion-sound-test')
        rings = page.evaluate('window.rings')
        self.assertGreater(rings, 0)
        self.assertFalse(page.is_checked('#completion-sound'))
        page.check('#completion-sound')
        self.assertEqual(reply('done', success=False), rings)
        self.assertEqual(reply('done'), rings)
        self.assertEqual(reply('cancelled', message='Cancelled'), rings)
        self.assertEqual(reply('error', message='Error'), rings)
        self.assertGreater(reply('done', success=True), rings)
        self.assertEqual(self.errors, [])

    def test_recipients_rules_and_back(self):
        page = self.page
        self.notifications()
        page.evaluate('pollProcessors()')
        self.assertNotIn('/api/inference/availability', self.requests)
        first, second = page.locator('#notification-cameras details').all()
        first.locator('summary').click()
        second.locator('summary').click()
        second.get_by_label('24').check()
        for name in ('23', 'Bip', 'Desk'):
            first.get_by_label(name).check()
        first.get_by_text('Edit notification rules').click()
        page.fill('#camera-cooldown', '555')
        page.click('#notification-rules-back')
        first.get_by_text('Save recipients').click()
        first.get_by_text('Recipients saved.').wait_for()
        self.assertEqual(self.update, {'destinations': [
            {'channel': 'telegram', 'recipient': 23}, {'channel': 'watch', 'recipient': 'bip'},
            {'channel': 'pager', 'recipient': 'desk'}]})
        self.assertEqual(self.cameras[1]['destinations'], [])
        first.get_by_text('Edit notification rules').click()
        self.assertEqual(page.input_value('#camera-cooldown'), '555')
        page.click('#notification-rules-form button[type=submit]')
        page.wait_for_selector('#notification-rules', state='hidden')
        self.assertEqual(set(self.update), {'rules'})
        self.assertEqual(self.update['rules'][0]['cooldown'], 555)
        for button, back in [('watches-button', 'watches-close'), ('pagers-button', 'pagers-close'),
                             ('notification-bot', 'telegram-close')]:
            page.click('#' + button)
            if button == 'pagers-button':
                page.locator('#pager-list').get_by_text('Edit', exact=True).click()
                self.assertEqual(page.input_value('#pager-completion-mode'), 'reply')
            page.click('#' + back)
            self.assertTrue(second.get_by_label('24').is_checked())
        page.click('#notifications-close')
        self.assertTrue(page.is_visible('#processor-dialog'))
        page.click('#processor-close')
        self.assertEqual(self.errors, [])

    def test_mobile_camera_shortcut(self):
        page = self.page
        page.set_viewport_size(dict(width=360, height=740))
        self.remote = True
        self.cameras[0]['destinations'] = [dict(channel='pager', recipient='desk'),
                                            dict(channel='watch', recipient='removed')]
        self.open_menu('cameras')
        page.locator('#camera-list').get_by_text('Edit / rename').first.click()
        page.fill('#camera-password', 'unsaved')
        page.fill('#camera-prompt', 'New prompt')
        page.click('#camera-notifications')
        page.get_by_text('removed · Unavailable').wait_for()
        self.assertTrue(page.get_by_label('Desk').is_disabled())
        self.assertTrue(page.get_by_label('Desk').is_checked())
        page.get_by_label('23').check()
        self.assertTrue(page.eval_on_selector('#notifications-dialog', 'd => d.scrollWidth <= d.clientWidth'))
        page.get_by_text('Edit notification rules').click()
        self.assertEqual(page.input_value('#camera-password'), 'unsaved')
        self.assertEqual(page.input_value('#camera-prompt'), 'New prompt')
        page.click('#camera-notifications')
        self.assertTrue(page.get_by_label('23').is_checked())
        page.keyboard.press('Escape')
        page.wait_for_selector('#notifications-dialog', state='hidden')
        self.assertTrue(page.is_visible('#camera-form'))
        self.assertEqual(self.errors, [])
